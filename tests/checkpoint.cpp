#include <adjointforge/checkpoint.hpp>
#include <adjointforge/second_order.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/serialization.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <future>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Index = std::size_t;
using Buffer = std::vector<double>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a checkpoint evaluation error");
}

void same(const Buffer& got, const Buffer& expected, const char* message) {
    for (Index i = 0; i < got.size(); ++i)
        check(got[i] == expected[i] && std::signbit(got[i]) == std::signbit(expected[i]), message);
}

void compare(const af::Function& f, const Buffer& x, Index rows) {
    auto ordinary = f.createWorkspace();
    Buffer y(rows*f.outputCount()), g(x.size()), seeds(y.size());
    Buffer values(y.size()), gradients(g.size());
    for (Index i = 0; i < seeds.size(); ++i)
        seeds[i] = (static_cast<double>((i*17)%11) - 5.0) / 4.0;

    const af::SecondOrder second(f);
    auto scratch = second.createWorkspace();
    const auto n = f.inputCount();
    Buffer directions(x.size()), point(n), step(n), gradient(n), product(n);
    for (Index i = 0; i < directions.size(); ++i)
        directions[i] = static_cast<double>(i%7)*0.25 - 0.5;
    std::vector<Buffer> reference(f.outputCount(), Buffer(x.size()));
    for (Index k = 0; k < f.outputCount(); ++k) {
        for (Index r = 0; r < rows; ++r) {
            for (Index j = 0; j < n; ++j) {
                point[j] = x[r*n+j];
                step[j] = directions[r*n+j];
            }
            second.evaluate(scratch, point, step, gradient, product, k);
            for (Index j = 0; j < n; ++j) reference[k][r*n+j] = product[j];
        }
    }

    // Include a checkpoint at every operation, partial final blocks and one
    // block covering the entire graph, even with a maximal caller limit.
    const Index blocks[]{0, 1, 2, 7, 31, f.nodeCount(), (std::numeric_limits<Index>::max)()};
    for (Index size : blocks) {
        const af::CheckpointPlan plan(f, size);
        auto w = plan.createWorkspace();
        auto h = plan.createHvpWorkspace();
        Buffer selected(rows), products(x.size());
        const af::BatchView batch{rows, {x.data(), x.size()}, {values.data(), values.size()}};
        const af::BufferView grad{gradients.data(), gradients.size()};
        for (Index k = 0; k <= f.outputCount(); ++k) {
            std::fill(values.begin(), values.end(), missing);
            std::fill(gradients.begin(), gradients.end(), missing);
            if (k == f.outputCount()) {
                af::evaluateBatchVjp(f, ordinary, x, rows, y, seeds, g);
                if (size == 1) plan.evaluateBatchVjp(w, x, rows, values, seeds, gradients);
                else plan.evaluateBatchVjp(w, batch, {seeds.data(), seeds.size()}, grad);
            } else {
                af::evaluateBatch(f, ordinary, x, rows, y, &g, k);
                if (k % 2) plan.evaluateBatch(w, batch, grad, k);
                else plan.evaluateBatch(w, x, rows, values, gradients, k);
            }
            same(values, y, "Checkpoint changed a forward value");
            same(gradients, g, "Checkpoint changed a gradient");
            if (k == f.outputCount()) continue;
            std::fill(gradients.begin(), gradients.end(), missing);
            std::fill(products.begin(), products.end(), missing);
            if (k % 2) {
                plan.evaluateBatchHvp(h, {rows, batch.inputs, {selected.data(), rows}},
                    {directions.data(), directions.size()}, grad, {products.data(), products.size()}, k);
            } else {
                plan.evaluateBatchHvp(h, x, directions, rows, selected, gradients, products, k);
            }
            for (Index j = 0; j < rows; ++j) {
                const double expected = y[j*f.outputCount()+k];
                check(selected[j] == expected && std::signbit(selected[j]) == std::signbit(expected),
                      "Checkpoint HVP changed a selected value");
            }
            same(gradients, g, "Checkpoint HVP changed a gradient");
            same(products, reference[k], "Checkpoint changed a Hessian-vector product");
        }
    }
}

void randomGraphs() {
    std::minstd_rand rng(7319);
    for (unsigned trial = 0; trial < 16; ++trial) {
        af::Recorder r;
        const auto x = r.input(), y = r.input(), early = af::fma(x, y, x);
        (void)r.input(); // Its slot can be reused. Its final adjoint must stay zero.
        const auto z = r.input();
        std::vector<af::Scalar> history{x, y, z, early};
        auto p = early;
        for (unsigned i = 0; i < 63 + trial; ++i) {
            const auto a = history[rng()%history.size()], b = history[rng()%history.size()];
            const auto t = (p + a)*0.25;
            switch (rng()%8) {
            case 0: p = af::fma(t, t, t); break;
            case 1: p = af::select(a <= b, t, -t); break;
            case 2: p = af::log1p(t*t); break;
            case 3: p = af::sin(t) / (1.0 + b*b); break;
            case 4: p = af::pow(0.5 + t*t, 1.0 + b*0.125); break;
            case 5: p = af::atan2(t, 1.0 + a*a); break;
            case 6: p = af::fma(t, b, t); break;
            default: p = t + (b-b); break;
            }
            history.push_back(p);
        }
        // Keep early values live through many overwrites and seed the
        // same output twice, including direct input and constant outputs.
        const auto last = p * early + z;
        const auto f = r.finalize({last, x, -0.0, early, last, history[17]});
        Buffer data(9*f.inputCount());
        for (double& value : data) value = static_cast<double>(rng()%257)/256.0 - 0.5;
        data[0] = -0.0;
        compare(f, data, 9);
        compare(af::deserialize(af::serialize(af::optimize(f))), data, 9);
    }
}

void layouts() {
    af::Recorder r;
    compare(r.finalize({-0.0, 7.0}), {}, 3);
    const auto x = r.input(), y = r.input();
    compare(r.finalize({y, x, y}), {-0.0, 1, 2, -3}, 2); // No computed nodes.
    auto chain = af::fma(x, x, x);
    for (unsigned i = 0; i < 4097; ++i) chain = -chain;
    const auto f = r.finalize({chain, chain*y});
    const af::CheckpointPlan plan(f);
    check(plan.workspaceBytes() + plan.mappingBytes() < f.workspaceBytes(),
          "Checkpoint plan did not save memory on a long narrow graph");
    compare(f, {-1, 4, 3, 5}, 2);
}

void wideAndShared() {
    for (const Index count : {256u, 257u, 65536u, 65537u}) {
        af::Recorder r;
        const auto first = r.input();
        for (Index i = 1; i + 1 < count; ++i) (void)r.input();
        const auto last = r.input();
        const auto f = r.finalize((first + last) * last);
        const af::CheckpointPlan plan(f, 1);
        const Index bytes = count <= 256 ? 1 : count <= 65536 ? 2 : 4;
        check(plan.blockCount() == 2 && plan.blockSize() == 1 &&
              plan.mappingBytes() == bytes*f.nodeCount(), "Wide checkpoint layout");
        const auto run = [plan, count](double x) {
            auto w = plan.createWorkspace();
            Buffer inputs(count), values(1), gradient(count, missing);
            inputs.front() = x;
            inputs.back() = 3;
            plan.evaluateBatch(w, inputs, 1, values, gradient);
            check(values[0] == 3*(x+3) && gradient.front() == 3 && gradient.back() == x+6,
                  "Wide checkpoint result");
            for (Index i = 1; i + 1 < count; ++i) check(gradient[i] == 0, "Unused input");
            auto h = plan.createHvpWorkspace();
            Buffer products(count, missing);
            const auto v = plan.evaluateHvp(h, inputs, inputs, gradient, products);
            check(v == values[0] && products.front() == 3 && products.back() == x+6,
                  "Wide HVP result");
            same(products, gradient, "Homogeneous quadratic HVP");
        };
        auto other = std::async(std::launch::async, run, 2.0);
        run(-5.0);
        other.get();
    }
}

void failures() {
    af::Recorder r;
    const auto x = r.input(), root = af::sqrt(x);
    const af::CheckpointPlan plan(r.finalize({root, root, x*x}), 1);
    auto w = plan.createWorkspace();
    Buffer inputs{4, 0, 9}, values(9), gradients(3);
    Buffer seeds{1, 1, 0, 1, -1, 3, 0, 0, 1};
    auto run = [&] { plan.evaluateBatchVjp(w, inputs, 3, values, seeds, gradients); };
    auto failed = [&] {
        check(values[0] == 2 && values[1] == 2 && values[2] == 16 && gradients[0] == 0.5,
              "Lost valid prefix");
        for (Index i = 3; i < values.size(); ++i) check(std::isnan(values[i]), "Stale price");
        check(std::isnan(gradients[1]) && std::isnan(gradients[2]), "Stale gradient");
    };
    run(); // Opposite seeds bypass the singular derivative.
    check(gradients == Buffer{0.5, 0, 18}, "Duplicate output weights");
    seeds[4] = 0;
    rejects<std::domain_error>(run);
    failed();
    seeds[3] = missing;
    rejects<std::domain_error>(run);
    failed();
    seeds[3] = seeds[4] = (std::numeric_limits<double>::max)();
    rejects<std::overflow_error>(run);
    failed();
    seeds[3] = seeds[4] = 0;
    inputs[1] = -1;
    rejects<std::domain_error>(run); // Even zero-weighted forward values must be valid.
    failed();
    inputs[1] = 1;
    run();
    check(gradients == Buffer{0.5, 6, 18}, "Recovery after failed replay");
}

void contracts() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize(x*x);
    const af::CheckpointPlan plan(f, 1);
    auto old = plan.createWorkspace();
    auto w = std::move(old);
    auto foreign = af::CheckpointPlan(f, 2).createWorkspace();
    Buffer data{2, 3, 4, 5, 6, 7}, values(2, 8), gradients(2, 9);
    const auto before = data;
    const af::BatchView batch{2, {data.data(), 2}, {values.data(), 2}};
    const af::BufferView grad{gradients.data(), 2};
    using Invalid = std::invalid_argument;
    plan.evaluateBatch(w, {0, {}, {}}, {});
    rejects<Invalid>([&] { plan.evaluateBatch(old, batch, grad); });
    rejects<Invalid>([&] { plan.evaluateBatch(foreign, batch, grad); });
    rejects<Invalid>([&] { plan.evaluateBatch(w, batch, {data.data()+1, 2}); });
    rejects<Invalid>([&] { plan.evaluateBatchVjp(w, batch, {data.data()+3, 2}, {data.data()+2, 2}); });
    rejects<Invalid>([&] { plan.evaluateBatchVjp(w, batch, {nullptr, 2}, grad); });
    rejects<Invalid>([&] { plan.evaluateBatchVjp(w, values, 2, values, gradients, gradients); });
    rejects<std::out_of_range>([&] { plan.evaluateBatch(w, batch, grad, 1); });
    const auto huge = (std::numeric_limits<Index>::max)();
    rejects<std::length_error>([&] { plan.evaluateBatch(w, {huge, {}, {}}, {}); });
    check(data == before && values == Buffer(2, 8) && gradients == Buffer(2, 9),
          "Checkpoint preflight changed caller buffers");
    const auto copy = plan;
    copy.evaluateBatchVjp(w, batch, batch.inputs, grad);
    check(values == Buffer{4, 9} && gradients == Buffer{8, 18}, "Aliased read-only buffers");
}
} // namespace

int main() {
    layouts();
    wideAndShared();
    randomGraphs();
    failures();
    contracts();
}
