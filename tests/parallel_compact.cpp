#include "custom_model.hpp"
#include <adjointforge/parallel.hpp>
#include <cmath>
#include <future>
#include <limits>
#include <utility>

namespace {
using namespace custom_test;
using Invalid = std::invalid_argument;

void batches(Index workers, Index grain) {
    const auto f = model();
    const af::CheckpointPlan plan(f, 2);
    const auto compact = plan.valuePlan();
    af::ParallelEvaluator values(compact, workers, grain), risk(plan, workers, grain);
    af::ParallelJvpEvaluator dual(compact, workers, grain);
    af::ParallelHvpEvaluator hvp(plan, workers, grain);
    check(values.workspaceBytes() == workers*compact.workspaceBytes() &&
          dual.workspaceBytes() == workers*compact.jvpWorkspaceBytes() &&
          risk.workspaceBytes() == workers*plan.workspaceBytes() &&
          hvp.workspaceBytes() == workers*plan.hvpWorkspaceBytes(), "Worker byte accounting");
    auto run = [&](double offset) {
        for (Index rows : {0, 1, 2, 5, 11, 64, 101}) {
            Data x(2*rows), d(2*rows), seeds(5*rows), y(5*rows), t(y.size()), g(x.size());
            Data v(rows), products(x.size()), expected, gradient, tangent, product, prices, weighted;
            for (Index i = 0; i < rows; ++i) {
                const double a = x[2*i] = static_cast<double>(i%7) - offset;
                const double b = x[2*i+1] = static_cast<double>(i%5) - 2;
                d[2*i] = 2;
                d[2*i+1] = -1;
                seeds[5*i+2] = 1;
                seeds[5*i+3] = 2;
                seeds[5*i+4] = -3;
                const Reference ref(a,b,2,-1);
                expected.insert(expected.end(), ref.values.begin(), ref.values.end());
                prices.push_back(ref.values.front());
                gradient.insert(gradient.end(), ref.gradient.begin(), ref.gradient.end());
                tangent.insert(tangent.end(), ref.tangents.begin(), ref.tangents.end());
                product.insert(product.end(), ref.product.begin(), ref.product.end());
                weighted.push_back((2*a+6) - 48*a);
                weighted.push_back(2*(6+8*b));
            }
            const af::BatchView batch{rows, {x.data(), x.size()}, {y.data(), y.size()}};
            const af::BufferView grad{g.data(), g.size()};
            values.evaluate(batch);
            check(y == expected, "Parallel compact values");
            risk.evaluate(x, rows, y);
            check(y == expected, "Parallel checkpoint values");
            risk.evaluate(batch, grad);
            check(y == expected && g == gradient, "Parallel checkpoint gradient");
            risk.evaluateVjp(x, rows, y, seeds, g);
            check(g == weighted, "Parallel checkpoint VJP");
            dual.evaluate(batch, {d.data(), d.size()}, {t.data(), t.size()});
            check(y == expected && t == tangent, "Parallel compact JVP");
            hvp.evaluate(x, d, rows, v, g, products);
            check(v == prices && g == gradient && products == product, "Parallel checkpoint HVP");
        }
    };
    auto other = std::async(std::launch::async, run, 1.0);
    run(-4.0);
    other.get();
}

void failures() {
    struct Early {};
    struct Later {};
    const af::CustomUnary f([](double x) {
        if (x == 8) throw Early{};
        if (x == 18) throw Later{};
        return x*x;
    }, [](double x) { return 2*x; }, [](double) { return 2.0; });
    af::Recorder r;
    const auto x = r.input(), p = f(x);
    const af::CheckpointPlan plan(r.finalize({p, x+p}), 1);
    af::ParallelEvaluator price(plan.valuePlan(), 4), risk(plan, 4);
    af::ParallelJvpEvaluator dual(plan.valuePlan(), 4);
    af::ParallelHvpEvaluator hvp(plan, 4);
    constexpr Index rows = 25;
    Data inputs(rows, 2), d(rows, 3), y(2*rows), t(y.size()), g(rows), v(rows), h(rows);
    inputs[8] = 8;
    inputs[18] = 18;
    auto valid = [](const Data& values, Index columns, double first, double last) {
        for (Index i = 0; i < values.size(); ++i)
            check(i/columns < 8 ? values[i] == (i%columns ? last : first) : std::isnan(values[i]),
                  "Invalid result across partitions");
    };
    rejects<Early>([&] { price.evaluate(inputs, rows, y); });
    valid(y, 2, 4, 6);
    rejects<Early>([&] { risk.evaluate(inputs, rows, y, &g, 1); });
    valid(y, 2, 4, 6);
    valid(g, 1, 5, 5);
    rejects<Early>([&] { dual.evaluate(inputs, d, rows, y, t); });
    valid(y, 2, 4, 6);
    valid(t, 2, 12, 15);
    const af::BatchView view{rows, {inputs.data(), rows}, {v.data(), rows}};
    auto run = [&] { hvp.evaluate(view, {d.data(), rows}, {g.data(), rows}, {h.data(), rows}, 1); };
    rejects<Early>(run);
    valid(v, 1, 6, 6);
    valid(g, 1, 5, 5);
    valid(h, 1, 6, 6);
    inputs[8] = inputs[18] = 2;
    run();
    check(v == Data(rows,6) && g == Data(rows,5) && h == Data(rows,6), "Parallel recovery");
}

void contracts() {
    const auto f = model();
    const af::CheckpointPlan plan(f);
    const auto compact = plan.valuePlan();
    rejects<Invalid>([&] { af::ParallelEvaluator zero(plan, 0); });
    rejects<Invalid>([&] { af::ParallelEvaluator zero(compact, 2, 0); });
    rejects<Invalid>([&] { af::ParallelHvpEvaluator zero(plan, 0); });
    rejects<Invalid>([&] { af::ParallelJvpEvaluator zero(compact, 1, 0); });
    rejects<std::length_error>([&] {
        af::ParallelHvpEvaluator huge(plan, (std::numeric_limits<Index>::max)());
    });
    af::ParallelEvaluator old(compact, 2);
    auto values = std::move(old);
    check(old.workspaceBytes() == 0 && old.workers() == 0, "Moved value pool");
    Data x{1,2}, y(5, 11), g(2, 13), v(1, 14);
    rejects<std::logic_error>([&] { old.evaluate(x, 1, y); });
    rejects<Invalid>([&] { values.evaluate(x, 1, y, &g); });
    rejects<Invalid>([&] { values.evaluateVjp(x, 1, y, Data(5), g); });
    af::ParallelEvaluator reverse(plan, 2);
    rejects<std::out_of_range>([&] { reverse.evaluate(x, 1, y, &g, f.outputCount()); });
    af::ParallelJvpEvaluator j(compact, 2);
    af::ParallelHvpEvaluator h(plan, 2);
    rejects<Invalid>([&] { j.evaluate(x, x, 1, y, y); });
    rejects<Invalid>([&] { h.evaluate(x, x, 1, v, g, x); });
    const auto huge = (std::numeric_limits<Index>::max)();
    rejects<std::length_error>([&] { h.evaluate({huge, {}, {}}, {}, {}, {}); });
    check(y == Data(5,11) && g == Data(2,13) && v[0] == 14 && x == Data{1,2}, "Preflight");
    auto scratch = plan.createWorkspace();
    plan.evaluateBatch(scratch, x, 1, y);
    check(y == Reference(1,2,0,0).values, "Value-only checkpoint workspace");
    const af::Accelerator a(f);
    const af::JvpAccelerator b(f);
    const af::HvpAccelerator c(f);
    using Mode = af::WorkspaceMode;
    check(af::ParallelEvaluator(a, 2, Mode::valuesOnly).workspaceBytes() ==
              2*a.workspaceBytes(Mode::valuesOnly) &&
          af::ParallelJvpEvaluator(b, 2).workspaceBytes() == 2*b.workspaceBytes() &&
          af::ParallelHvpEvaluator(c, 2).workspaceBytes() == 2*c.workspaceBytes(),
          "Packed scratch estimate");
}

// A large multiplier sends a large seed and directional seed to the
// cancellation. Adding then subtracting either can erase a prior sum.
void arithmetic(Index block) {
    af::Recorder r;
    const auto x = r.input(), b = r.input(), scale = r.input();
    const auto square = x*x;
    const auto zero = square-square;
    const auto cancelled = zero*scale;
    const auto twice = square+square;
    const auto price = -(b - (twice + b*square + cancelled));
    const af::CheckpointPlan plan(r.finalize({price, -zero}), block);
    af::ParallelEvaluator values(plan.valuePlan(), 4), reverse(plan, 4);
    af::ParallelJvpEvaluator dual(plan.valuePlan(), 4);
    af::ParallelHvpEvaluator second(plan, 4);
    constexpr Index rows = 17;
    Data inputs, directions, expected, gradient, products, tangent, prices;
    for (Index i = 0; i < rows; ++i) {
        const double a = static_cast<double>(i) - 5;
        const double d = i%2 ? 0.25 : -0.5;
        inputs.insert(inputs.end(), {a, 0.5, 0x1p900});
        directions.insert(directions.end(), {d, -2.0, -0x1p900});
        // (2+b)*a^2 - b with b = 1/2 and db = -2.
        prices.push_back(2.5*a*a - 0.5);
        expected.insert(expected.end(), {prices.back(), -0.0});
        tangent.insert(tangent.end(), {5*a*d - 2*(a*a-1), 0.0});
        gradient.insert(gradient.end(), {5*a, a*a-1, 0.0});
        products.insert(products.end(), {5*d - 4*a, 2*a*d, 0.0});
    }
    Data y(2*rows), t(y.size()), g(inputs.size()), v(rows), h(g.size());
    const auto run = [&] {
        values.evaluate(inputs, rows, y);
        check(y == expected, "Compact arithmetic");
        for (Index i = 0; i < rows; ++i)
            check(std::signbit(y[2*i+1]), "Lost negative zero");
        dual.evaluate(inputs, directions, rows, y, t);
        check(y == expected && t == tangent, "Compact tangent arithmetic");
        reverse.evaluate(inputs, rows, y, &g);
        check(y == expected && g == gradient, "Checkpoint cancellation");
        second.evaluate(inputs, directions, rows, v, g, h);
        check(v == prices && g == gradient && h == products, "Checkpoint curvature cancellation");
    };
    run();
    const auto saved = inputs[3*9];
    inputs[3*9] = (std::numeric_limits<double>::max)();
    rejects<std::overflow_error>([&] { values.evaluate(inputs, rows, y); });
    rejects<std::overflow_error>([&] { second.evaluate(inputs, directions, rows, v, g, h); });
    check(v[8] == prices[8] && std::isnan(v[9]) && std::isnan(h.back()), "Arithmetic failure suffix");
    inputs[3*9] = saved;
    run();
}

void constants() {
    af::Recorder r;
    const af::CheckpointPlan plan(r.finalize({3,5}));
    Data x, g, h, v(7), y(14), t(14, 1);
    af::ParallelEvaluator(plan, 3).evaluate(x, 7, y, &g);
    af::ParallelHvpEvaluator(plan, 3).evaluate(x, x, 7, v, g, h, 1);
    af::ParallelJvpEvaluator(plan.valuePlan(), 3).evaluate(x, x, 7, y, t);
    check(v == Data(7,5) && y[12] == 3 && y[13] == 5 && t == Data(14), "Constant pool");
}
} // namespace

int main() {
    batches(1,1);
    batches(4,2);
    batches(3,(std::numeric_limits<Index>::max)());
    failures();
    contracts();
    for (Index block : {1, 3, 32}) arithmetic(block);
    constants();
}
