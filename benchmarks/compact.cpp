#include <adjointforge/adjointforge.hpp>
#include <adjointforge/compact.hpp>
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/second_order.hpp>
#ifdef AF_BENCH_PARALLEL
#include <adjointforge/parallel.hpp>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr double dt = 1.0 / 365.0;

// Term insurance with a unit death benefit and a linearly rising mortality hazard.
af::Function policy(std::size_t days) {
    af::Recorder r;
    const auto initial = r.input();
    const auto slope = r.input();
    const auto rate = r.input();
    const auto premium = r.input();
    const auto step = exp(-dt * rate);
    af::Scalar alive = 1.0, discount = 1.0, claims, annuity, halfway;
    for (std::size_t day = 0; day < days; ++day) {
        const double midpoint = (static_cast<double>(day) + 0.5) * dt;
        const auto hazard = initial + slope * midpoint;
        const auto deaths = alive * (-expm1(-dt * hazard));
        alive -= deaths;
        discount *= step;
        claims += discount * deaths;
        annuity += discount * alive;
        if (day + 1 == days / 2) halfway = alive;
    }
    const auto premiums = premium * dt * annuity;
    return r.finalize({premiums, claims, premiums - claims, halfway, alive});
}

// Integrate the hazard directly, then discount each end-of-day cash flow.
Buffer reference(const Buffer& x, std::size_t days, const Buffer& d,
                 Buffer& gradient, Buffer& tangent, Buffer& product) {
    double previousChange = 0.0, previousInitialChange = 0.0, previousSlopeChange = 0.0;
    product.assign(4, 0.0);
    tangent.assign(5, 0.0);
    double previousInitial = 0.0, previousSlope = 0.0;
    gradient.assign(4, 0.0);
    double previous = 1.0, premiums = 0.0, claims = 0.0, halfway = 0.0;
    for (std::size_t day = 1; day <= days; ++day) {
        const double t = static_cast<double>(day) / 365.0;
        const double survival = std::exp(-x[0] * t - 0.5 * x[1] * t * t);
        const double discount = std::exp(-x[2] * t);
        premiums += discount * survival * x[3] / 365.0;
        claims += discount * (previous - survival);
        if (day == days / 2) halfway = survival;
        // Differentiate premium income minus claims using integrated
        // survival. Both current and previous survival affect daily deaths.
        const double initial = -t * survival, slope = -0.5 * t * t * survival;
        const double premium = x[3] / 365.0;
        const double change = initial*d[0] + slope*d[1];
        const double shift = -t*discount*d[2];
        tangent[0] += (shift*survival + discount*change)*premium + discount*survival*d[3]/365.0;
        tangent[1] += shift*(previous-survival) + discount*(previousChange-change);
        if (day == days / 2) tangent[3] = change;
        // Directionally differentiate each integrated gradient component.
        const double initialChange = -t*change, slopeChange = -0.5*t*t*change;
        const double dp = d[3]/365.0;
        product[0] += shift*(premium*initial + initial - previousInitial) +
            discount*(dp*initial + (premium+1.0)*initialChange - previousInitialChange);
        product[1] += shift*(premium*slope + slope - previousSlope) +
            discount*(dp*slope + (premium+1.0)*slopeChange - previousSlopeChange);
        product[2] -= t*(shift*(premium*survival - (previous-survival)) +
            discount*(dp*survival + (premium+1.0)*change - previousChange));
        product[3] += (shift*survival + discount*change)/365.0;
        previousInitialChange = initialChange;
        previousSlopeChange = slopeChange;
        previousChange = change;
        gradient[0] += discount * (premium * initial + initial - previousInitial);
        gradient[1] += discount * (premium * slope + slope - previousSlope);
        gradient[2] -= t * discount * (premium * survival - (previous - survival));
        gradient[3] += discount * survival / 365.0;
        previousInitial = initial;
        previousSlope = slope;
        previous = survival;
    }
    tangent[2] = tangent[0] - tangent[1];
    tangent[4] = previousChange;
    return {premiums, claims, premiums - claims, halfway, previous};
}

void storage(const af::Function& f, const af::ValuePlan& plan) {
    const auto full = f.workspaceBytes(af::WorkspaceMode::valuesOnly);
    const auto compact = plan.workspaceBytes();
    const auto mapping = plan.mappingBytes();
    std::cout << "Nodes " << f.nodeCount() << ", outputs " << f.outputCount()
              << ", compact slots " << compact / sizeof(double)
              << "\nScratch bytes per worker, ordinary " << full << ", compact " << compact
              << "\nShared slot map bytes " << mapping
              << "\nWorkers    Ordinary bytes    Compact bytes including map\n";
    for (std::uint64_t workers : {1u, 4u, 16u})
        std::cout << std::setw(7) << workers << std::setw(18) << workers * full
                  << std::setw(31) << mapping + workers * compact << '\n';
    if (full > compact)
        std::cout << "First worker count with lower total bytes " << 1 + mapping / (full - compact) << '\n';
}

struct Scenario {
    Buffer input, expected, derivative;
};

template<class Evaluate>
void measure(const std::string& name, const std::vector<Scenario>& scenarios,
             std::size_t samples, bool risk, Evaluate evaluate) {
    Buffer output(scenarios.front().expected.size()), times(samples);
    Buffer derivative(risk ? scenarios.front().derivative.size() : 0);
    for (const auto& s : scenarios) {
        std::fill(derivative.begin(), derivative.end(), std::numeric_limits<double>::quiet_NaN());
        std::fill(output.begin(), output.end(), std::numeric_limits<double>::quiet_NaN());
        evaluate(s.input, output, derivative);
        for (std::size_t i = 0; i < derivative.size(); ++i)
            if (!(std::abs(derivative[i] - s.derivative[i]) <= 1e-10 * (1.0 + std::abs(s.derivative[i]))))
                throw std::runtime_error(name + " mismatch at derivative " + std::to_string(i));
        for (std::size_t i = 0; i < output.size(); ++i)
            if (!(std::abs(output[i] - s.expected[i]) <= 1e-11 * (1.0 + std::abs(s.expected[i]))))
                throw std::runtime_error(name + " mismatch at output " + std::to_string(i));
    }

    double checksum = 0.0;
    for (auto& time : times) {
        const auto start = Clock::now();
        for (const auto& s : scenarios) {
            evaluate(s.input, output, derivative);
            for (double value : output) checksum += value;
            for (double value : derivative) checksum += value;
        }
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        time = elapsed.count() / static_cast<double>(scenarios.size());
    }
    if (!std::isfinite(checksum)) throw std::runtime_error(name + " invalid checksum");
    std::sort(times.begin(), times.end());
    std::cout << name << "   " << std::fixed << std::setprecision(2) << times[samples / 2]
              << " us/scenario   checksum " << std::setprecision(10) << checksum << '\n';
}

#ifdef AF_BENCH_PARALLEL
struct Report {
    Buffer values, changes, products;
    void verify(const Report& reference) const {
        auto check = [](const Buffer& actual, const Buffer& expected) {
            for (std::size_t i = 0; i < expected.size(); ++i)
                if (!(std::abs(actual[i] - expected[i]) <= 1e-10 * (1.0 + std::abs(expected[i]))))
                    throw std::runtime_error("Parallel projection mismatch at " + std::to_string(i));
        };
        check(values, reference.values);
        check(changes, reference.changes);
        check(products, reference.products);
    }
};

template<class Pool, class Run>
void parallelTiming(const char* operation, Pool& pool, std::size_t samples, std::size_t rows,
                    const Report& expected, Run run) {
    const auto missing = std::numeric_limits<double>::quiet_NaN();
    Report out{Buffer(expected.values.size(), missing), Buffer(expected.changes.size(), missing),
               Buffer(expected.products.size(), missing)};
    run(out);
    out.verify(expected);
    Buffer times(samples);
    for (auto& time : times) {
        const auto start = Clock::now();
        run(out);
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        time = elapsed.count()/static_cast<double>(rows);
    }
    out.verify(expected);
    std::sort(times.begin(), times.end());
    std::cout << operation << ' ' << pool.workers() << ' ' << pool.workspaceBytes()
              << ' ' << std::setprecision(2) << times[samples/2] << '\n';
}

void parallel(const af::CheckpointPlan& plan, const std::vector<Scenario>& scenarios,
              const std::vector<Scenario>& directional, const std::vector<Scenario>& second,
              const Buffer& direction, std::size_t samples, bool sweep = false) {
    const auto rows = scenarios.size();
    Buffer x, d;
    Report prices, first, dual, curvature;
    auto append = [](Buffer& target, const Buffer& source) {
        target.insert(target.end(), source.begin(), source.end());
    };
    for (std::size_t i = 0; i < rows; ++i) {
        append(x, scenarios[i].input);
        append(d, direction);
        append(prices.values, scenarios[i].expected);
        append(first.changes, scenarios[i].derivative);
        append(dual.changes, directional[i].derivative);
        curvature.values.push_back(scenarios[i].expected[2]);
        append(curvature.products, second[i].derivative);
    }
    first.values = dual.values = prices.values;
    curvature.changes = first.changes;
    std::cout << "Parallel projection, shared map bytes " << plan.mappingBytes()
              << "\nOperation Workers PoolScratchBytes MedianUsPerScenario\n";
    for (std::size_t workers : {1u, 2u, 3u, 4u}) {
        if (!sweep && workers != 1 && workers != 4) continue;
        {
            af::ParallelEvaluator pool(plan.valuePlan(), workers);
            parallelTiming("Values", pool, samples, rows, prices,
                [&](Report& o) { pool.evaluate(x, rows, o.values); });
        }
        {
            af::ParallelJvpEvaluator pool(plan.valuePlan(), workers);
            parallelTiming("JVP", pool, samples, rows, dual,
                [&](Report& o) { pool.evaluate(x, d, rows, o.values, o.changes); });
        }
        {
            af::ParallelEvaluator pool(plan, workers);
            parallelTiming("Gradient", pool, samples, rows, first,
                [&](Report& o) { pool.evaluate(x, rows, o.values, &o.changes, 2); });
        }
        {
            af::ParallelHvpEvaluator pool(plan, workers);
            parallelTiming("HVP", pool, samples, rows, curvature,
                [&](Report& o) { pool.evaluate(x, d, rows, o.values, o.changes, o.products, 2); });
        }
    }
}
#endif

void benchmark(bool smoke, bool pools) {
    const std::size_t days = smoke ? 365 : 30 * 365;
    const std::size_t count = pools ? (smoke ? 5 : 24) : (smoke ? 2 : 8);
    const std::size_t samples = smoke ? 1 : 7;
    const Buffer direction{0.5, -0.25, 0.125, -0.0625};
    std::vector<Scenario> scenarios, directional, second, jacobians, hessians, midFirst, midSecond, midHessian;
    for (std::size_t i = 0; i < count; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(count - 1);
        Buffer x{0.001 + 0.004 * t, 0.0001 + 0.0002 * t, -0.01 + 0.06 * t, 0.003 + 0.002 * t};
        Buffer gradient, tangent, product;
        const auto expected = reference(x, days, direction, gradient, tangent, product);
        scenarios.push_back({x, expected, gradient});
        directional.push_back({x, expected, tangent});
        gradient.insert(gradient.begin(), expected[2]);
        second.push_back({x, gradient, product});
        if (pools) continue;

        // Output three is survival halfway through the term. It depends
        // only on initial hazard and slope, with a linear log probability.
        const auto half = static_cast<double>(days/2) / 365.0;
        const double a = -half, b = -0.5*half*half;
        midFirst.push_back({x, expected, {a*expected[3], b*expected[3], 0, 0}});
        midSecond.push_back({x, {expected[3], a*expected[3], b*expected[3], 0, 0},
                            {a*tangent[3], b*tangent[3], 0, 0}});
        // The intermediate Hessian is survival times the outer product
        // of the two log derivatives, padded with zero rate and premium rows.
        midHessian.push_back({x, {}, {
            a*a*expected[3], a*b*expected[3], 0, 0,
            b*a*expected[3], b*b*expected[3], 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0}});
        // Assemble both dense references from analytical basis derivatives.
        const auto n = x.size();
        Buffer jacobian(expected.size()*n), hessian(n*n);
        for (std::size_t col = 0; col < n; ++col) {
            Buffer basis(n);
            basis[col] = 1;
            reference(x, days, basis, gradient, tangent, product);
            for (std::size_t j = 0; j < tangent.size(); ++j) jacobian[j*n+col] = tangent[j];
            for (std::size_t j = 0; j < n; ++j) hessian[j*n+col] = product[j];
        }
        jacobians.push_back({x, expected, jacobian});
        hessians.push_back({x, {}, hessian});
    }
    const auto f = policy(days);
#ifdef AF_BENCH_PARALLEL
    if (pools) {
        const af::CheckpointPlan risk(f);
        std::cout << "Days " << days << ", scenarios " << count << ", samples " << samples
                  << ", nodes " << f.nodeCount() << '\n' << std::fixed;
        parallel(risk, scenarios, directional, second, direction, samples, true);
        return;
    }
#endif
    const auto start = Clock::now();
    const af::ValuePlan plan(f);
    const std::chrono::duration<double, std::milli> setup = Clock::now() - start;
    std::cout << "Days " << days << ", scenarios " << count << ", samples " << samples
              << ", plan construction " << setup.count() << " ms\n";
    storage(f, plan);

    auto w = f.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto compact = plan.createWorkspace();
    measure("Ordinary", scenarios, samples, false, [&](const Buffer& x, Buffer& y, Buffer&) {
        w.setInputs(x);
        f.forward(w);
        for (std::size_t i = 0; i < y.size(); ++i) y[i] = w.value(i);
    });
    measure("Compact ", scenarios, samples, false, [&](const Buffer& x, Buffer& y, Buffer&) {
        plan.evaluate(compact, x, y);
    });

    auto full = f.createWorkspace();
    auto dual = plan.createJvpWorkspace();
    std::cout << "JVP scratch bytes per worker, ordinary " << f.workspaceBytes()
              << ", compact " << plan.jvpWorkspaceBytes() << ", shared map " << plan.mappingBytes() << '\n';
    measure("Ordinary JVP", directional, samples, true, [&](const Buffer& x, Buffer& y, Buffer& t) {
        full.setInputs(x);
        f.forward(full);
        f.jvp(full, direction, t);
        for (std::size_t i = 0; i < y.size(); ++i) y[i] = full.value(i);
    });
    measure("Compact JVP ", directional, samples, true, [&](const Buffer& x, Buffer& y, Buffer& t) {
        plan.evaluateJvp(dual, x, direction, y, t);
    });

    const auto setupStart = Clock::now();
    const af::CheckpointPlan risk(f);
    const std::chrono::duration<double, std::milli> elapsed = Clock::now() - setupStart;
    std::cout << "Reverse blocks " << risk.blockCount() << ", nodes per block " << risk.blockSize()
              << ", plan construction " << elapsed.count() << " ms\n"
              << "Reverse scratch bytes per worker, ordinary " << f.workspaceBytes()
              << ", checkpoint " << risk.workspaceBytes()
              << ", shared map " << risk.mappingBytes() << '\n';
    auto checkpoint = risk.createWorkspace();
    measure("Full reverse", scenarios, samples, true, [&](const Buffer& x, Buffer& y, Buffer& g) {
        af::evaluateBatch(f, full, x, 1, y, &g, 2);
    });
    measure("Checkpoint  ", scenarios, samples, true, [&](const Buffer& x, Buffer& y, Buffer& g) {
        risk.evaluateBatch(checkpoint, x, 1, y, g, 2);
    });

    const af::SecondOrder model(f);
    auto scratch = model.createWorkspace();
    auto blocks = risk.createHvpWorkspace();
    Buffer gradient(f.inputCount());
    std::cout << "HVP scratch bytes per worker, ordinary " << model.workspaceBytes()
              << ", checkpoint " << risk.hvpWorkspaceBytes() << ", shared map " << risk.mappingBytes() << '\n';
    measure("Ordinary HVP  ", second, samples, true, [&](const Buffer& x, Buffer& y, Buffer& h) {
        y[0] = model.evaluate(scratch, x, direction, gradient, h, 2);
        std::copy(gradient.begin(), gradient.end(), y.begin()+1);
    });
    measure("Checkpoint HVP", second, samples, true, [&](const Buffer& x, Buffer& y, Buffer& h) {
        y[0] = risk.evaluateHvp(blocks, x, direction, gradient, h, 2);
        std::copy(gradient.begin(), gradient.end(), y.begin()+1);
    });
    std::cout << "Dense projection, inputs 4, outputs 5, Hessian output 2\n";
    measure("Ordinary Jacobian", jacobians, samples, true, [&](const Buffer& x, Buffer& y, Buffer& j) {
        full.setInputs(x);
        f.forward(full);
        f.jacobian(full, j);
        for (std::size_t i = 0; i < y.size(); ++i) y[i] = full.value(i);
    });
    measure("Checkpoint Jacobian", jacobians, samples, true, [&](const Buffer& x, Buffer& y, Buffer& j) {
        risk.jacobian(checkpoint, x, y, j);
    });
    measure("Ordinary Hessian", hessians, samples, true, [&](const Buffer& x, Buffer&, Buffer& h) {
        model.hessian(scratch, x, h, 2);
    });
    measure("Checkpoint Hessian", hessians, samples, true, [&](const Buffer& x, Buffer&, Buffer& h) {
        risk.hessian(blocks, x, h, 2);
    });
    std::cout << "Intermediate projection, day " << days/2 << ", output 3\n";
    measure("Ordinary Gradient", midFirst, samples, true, [&](const Buffer& x, Buffer& y, Buffer& g) {
        af::evaluateBatch(f, full, x, 1, y, &g, 3);
    });
    measure("Checkpoint Gradient", midFirst, samples, true, [&](const Buffer& x, Buffer& y, Buffer& g) {
        risk.evaluateBatch(checkpoint, x, 1, y, g, 3);
    });
    measure("Ordinary HVP", midSecond, samples, true, [&](const Buffer& x, Buffer& y, Buffer& h) {
        y[0] = model.evaluate(scratch, x, direction, gradient, h, 3);
        std::copy(gradient.begin(), gradient.end(), y.begin()+1);
    });
    measure("Checkpoint HVP", midSecond, samples, true, [&](const Buffer& x, Buffer& y, Buffer& h) {
        y[0] = risk.evaluateHvp(blocks, x, direction, gradient, h, 3);
        std::copy(gradient.begin(), gradient.end(), y.begin()+1);
    });
    std::cout << "Intermediate Hessian, day " << days/2 << ", output 3\n";
    measure("Ordinary Hessian", midHessian, samples, true, [&](const Buffer& x, Buffer&, Buffer& h) {
        model.hessian(scratch, x, h, 3);
    });
    measure("Checkpoint Hessian", midHessian, samples, true, [&](const Buffer& x, Buffer&, Buffer& h) {
        risk.hessian(blocks, x, h, 3);
    });
#ifdef AF_BENCH_PARALLEL
    parallel(risk, scenarios, directional, second, direction, samples);
#endif
}
} // namespace

int main(int argc, char** argv) {
#ifdef AF_BENCH_PARALLEL
    const bool pools = argc > 1 && std::string_view(argv[1]) == "--pools";
#else
    constexpr bool pools = false;
#endif
    const int next = pools ? 2 : 1;
    const bool smoke = argc == next + 1 && std::string_view(argv[next]) == "--smoke";
    if (argc != next && !smoke) {
        std::cerr << "Usage: adjointforge_compact_benchmark "
#ifdef AF_BENCH_PARALLEL
                     "[--pools] "
#endif
                     "[--smoke]\n";
        return 2;
    }
    benchmark(smoke, pools);
}
