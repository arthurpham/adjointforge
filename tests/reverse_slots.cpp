#include <adjointforge/custom.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/parallel.hpp>
#include <adjointforge/reduction.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Vec = std::vector<double>;
constexpr Size rows = 35; // Four full blocks and a tail even on AVX-512.

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void compare(const Vec& result, const Vec& reference) {
    for (Size k = 0; k < result.size(); ++k)
        check(std::abs(result[k] - reference[k]) <= 1e-12*(1.0 + std::abs(reference[k])),
              "Reverse slot replay disagrees with scalar batch");
}

af::Function model() {
    af::Recorder r;
    auto x = r.input(), y = r.input(), z = r.input();
    (void)r.input();
    const af::CustomUnary cubic([](double v) { return v*v*v; }, [](double v) { return 3*v*v; });
    auto p = x;
    std::vector<af::Scalar> outputs{x, 2.5};
    for (Size k = 0; k < 48; ++k) {
        auto a = p*0.25 + y;
        auto b = a*a + 1.0;
        auto c = af::log1p(b) - af::log(b);
        auto u = af::fma(a, a, a);
        auto v = af::fma(a, c, a) - af::fma(c, a, a);
        auto w = af::fma(c, u, v);
        auto e = af::exp(-b) + af::tan(c);
        auto t = af::select(a > 0, cubic(w), af::sin(a));
        p = ((t + e) / b - (w - w)) * 0.125 + (b / b - 1.0);
        if (k % 17 == 0) outputs.push_back(p);
    }
    // A computed predicate with no derivative users, and two guards
    // that switch the entire block to interpreted reverse rules.
    auto guard = af::select(x*x > 0.1, p, -p);
    auto root = af::select(z > 0, af::sqrt(z), 0.0);
    auto tail = guard + root + af::exp(z - 745.0);
    outputs.insert(outputs.end(), {guard, tail, p, tail});
    return r.finalizeAndReset(outputs);
}

void verify(const af::Function& f, af::Backend backend, af::Compilation mode) {
    const af::Accelerator plan(f, backend, mode);
    const auto dense = 2*plan.workspaceBytes(af::WorkspaceMode::valuesOnly);
    if (plan.width() > 1) {
        check(plan.mappingBytes() == 4*f.nodeCount(), "Missing shared map");
        check(plan.workspaceBytes() + plan.mappingBytes() < dense, "Map costs more than it saves");
    } else {
        check(!plan.mappingBytes() && plan.workspaceBytes() == dense, "Unexpected scalar layout");
    }

    auto w = plan.createWorkspace();
    auto scalar = f.createWorkspace();
    Vec inputs, values(f.outputCount()*rows), expected(values.size());
    for (Size i = 0; i < rows; ++i) {
        const double x = static_cast<double>(i%9)/8 - 0.5;
        inputs.insert(inputs.end(), {x, x/4, i%3 ? 746.0 : 0.0, 17.0});
    }
    Vec gradient(inputs.size()), reference(inputs.size()), seeds(values.size());
    for (Size pass = 0; pass < 3; ++pass) {
        if (pass == 1) for (Size i = 0; i < rows; ++i) inputs[4*i+2] = 746.0;
        if (pass == 2) for (Size i = 0; i < rows; ++i) inputs[4*i+2] = 0.0;
        for (Size output = 0; output < f.outputCount(); ++output) {
            af::evaluateBatch(f, scalar, inputs, rows, expected, &reference, output);
            plan.evaluate(w, inputs, rows, values, &gradient, output);
            compare(values, expected);
            compare(gradient, reference);
        }
        for (Size i = 0; i < seeds.size(); ++i)
            seeds[i] = static_cast<double>((i+pass)%7)/4.0 - 0.75;
        af::evaluateBatchVjp(f, scalar, inputs, rows, expected, seeds, reference);
        plan.evaluateVjp(w, inputs, rows, values, seeds, gradient);
        compare(values, expected);
        compare(gradient, reference);
    }

    af::ParallelEvaluator pool(plan, 3, af::WorkspaceMode::valuesAndGradients, 1);
    check(pool.workspaceBytes() == 3*plan.workspaceBytes(), "Shared map charged per worker");
    pool.evaluateVjp(inputs, rows, values, seeds, gradient);
    compare(values, expected);
    compare(gradient, reference);

    af::LoopReducer reducer(plan, f.inputCount(), {4, 2, f.outputCount()-1});
    Vec sums(f.outputCount()), g(f.inputCount());
    reducer.reduce(rows, {inputs.data(), g.size()}, {}, {{sums.data(), sums.size()}, {g.data(), g.size()}});
    scalar.setInputs(inputs.data(), g.size());
    f.forward(scalar);
    f.reverse(scalar, f.outputCount()-1);
    for (Size k = 0; k < g.size(); ++k)
        check(std::abs(g[k]/rows - scalar.gradient(k)) < 1e-11, "Reduced gradient mismatch");
}

// An overflowing seed must reach a checked slot even after a long chain.
// The first two operations have a zero derivative, despite active inputs.
void hiddenOverflow(af::Backend backend, af::Compilation mode, bool quotient) {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    for (Size k = 0; k < 160; ++k) x = 0.5*x + 1.0;
    auto p = quotient ? x/x - 1.0 : x-x;
    for (Size k = 0; k < 160; ++k) p = p*2.0;
    auto f = r.finalizeAndReset(p*y);
    af::Accelerator plan(f, backend, mode);
    auto w = plan.createWorkspace();
    Vec inputs(rows*2, 1.0), values(rows), gradient(inputs.size());
    constexpr Size bad = 11;
    inputs[2*bad+1] = (std::numeric_limits<double>::max)();
    bool failed = false;
    try { plan.evaluate(w, inputs, rows, values, &gradient); }
    catch (const std::overflow_error&) { failed = true; }
    check(failed, "Lost nonfinite intermediate at a cancelled derivative");
    for (Size i = 0; i < rows; ++i) {
        if (i < bad) check(values[i] == 0 && gradient[2*i] == 0, "Incorrect successful prefix");
        else check(std::isnan(values[i]) && std::isnan(gradient[2*i+1]), "Incomplete failure suffix");
    }
    inputs[2*bad+1] = 1.0;
    plan.evaluate(w, inputs, rows, values, &gradient);
    check(gradient == Vec(gradient.size()), "Stale slots after failure");
}
} // namespace

int main() {
    const auto raw = model(), reduced = af::optimize(raw);
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            verify(raw, target, mode);
            verify(reduced, target, mode);
            hiddenOverflow(target, mode, true);
            hiddenOverflow(target, mode, false);
        }
    }
}
