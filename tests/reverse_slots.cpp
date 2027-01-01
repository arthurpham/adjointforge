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
    for (Size k = 0; k < 128; ++k) {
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
    const auto dense = 2*plan.width()*(f.nodeCount() + plan.compiled())*sizeof(double);
    if (plan.width() > 1) {
        const bool compact = plan.workspaceBytes(af::WorkspaceMode::valuesOnly) < dense/2;
        check(plan.mappingBytes() == (compact ? 8 : 4)*f.nodeCount(), "Missing shared map");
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

// A long sum has no primal dependencies in reverse. Preserve an early
// output, a remote consumer, late literals, and repeated VJP seeds.
void regions(af::Backend backend, af::Compilation mode) {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    (void)r.input();
    (void)r.input();
    auto early = x + y, saved = early + y, value = saved;
    for (Size k = 0; k < 5000; ++k) value = value + x;
    auto result = -(value + 1.25) + saved*y;
    auto f = r.finalizeAndReset({early, result, result});
    verify(f, backend, mode);
    af::Accelerator plan(f, backend, mode);
    if (plan.width() >= 4) {
        check(plan.mappingBytes() == 8*f.nodeCount(), "Expected both maps");
        check(plan.workspaceBytes() < 5*sizeof(double)*f.nodeCount(), "Excess forward storage");
    }
    auto w = plan.createWorkspace(af::WorkspaceMode::valuesOnly);
    Vec inputs(4*rows, 1.0), values(rows*3);
    for (int pass = 0; pass < 2; ++pass) {
        plan.evaluate(w, inputs, rows, values);
        for (Size i = 0; i < rows; ++i)
            check(values[3*i] == 2 && values[3*i+1] == -5001.25 &&
                  values[3*i+2] == -5001.25, "Stale temporary or literal");
    }
}

// Combine chains with readers outside the chain, both operand orders,
// repeated operands, overwritten branches and a passive denominator.
af::Function chains() {
    af::Recorder r;
    auto x = r.input(), y = r.input(), z = r.input();
    (void)r.input();
    auto running = x;
    std::vector<af::Scalar> outputs;
    for (Size i = 0; i < 540; ++i) {
        auto stored = y - running;
        auto left = -(stored + x);
        auto right = y - left;
        auto twice = right + right;
        auto scale = i%2 ? 0.125*twice : twice*0.125;
        auto candidate = (scale + stored)/4.0;
        auto branch = af::select(z > 0, candidate, -candidate);
        running = branch + y*right;
        if (i%131 == 5) outputs.push_back(stored);
    }
    outputs.insert(outputs.end(), {running, running});
    return r.finalizeAndReset(outputs);
}

// A nonfinite result in the first region must be reported even if
// later operations would hide it. Retry borrows the same value buffer.
void regionFailure(af::Backend backend, af::Compilation mode) {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    auto v = x + x;
    for (Size k = 0; k < 5000; ++k) v = v + y;
    // A nonfinite value must survive the shared chain, including
    // multiplication by zero, until it is checked before a reciprocal.
    v = 1.0 / (1.0 + 0.0*(-v));
    auto f = r.finalizeAndReset(af::select(v > 0, x, y));
    af::Accelerator plan(f, backend, mode);
    auto w = plan.createWorkspace();
    Vec inputs(2*rows, 1.0), values(rows), gradient(inputs.size());
    inputs[22] = (std::numeric_limits<double>::max)();
    bool failed = false;
    try { plan.evaluate(w, inputs, rows, values, &gradient); }
    catch (const std::overflow_error&) { failed = true; }
    check(failed, "Lost overflow across regions");
    for (Size i = 0; i < rows; ++i)
        check(i < 11 ? values[i] == 1 : std::isnan(values[i]), "Incorrect region failure prefix");
    inputs[22] = 1.0;
    plan.evaluate(w, inputs, rows, values, &gradient);
    for (Size i = 0; i < rows; ++i)
        check(values[i] == 1 && gradient[2*i] == 1 && gradient[2*i+1] == 0, "Failed retry");
}

// Only the running input gradient overflows. A delayed store must reach
// the final finiteness check before publishing any part of the block.
void inputOverflow(af::Backend backend, af::Compilation mode) {
    af::Recorder r;
    auto b = r.input(), coupon = r.input(), weight = r.input();
    for (Size k = 0; k < 512; ++k) b = b + coupon;
    af::Accelerator plan(r.finalizeAndReset(b*weight), backend, mode);
    auto w = plan.createWorkspace();
    Vec inputs(3*rows), values(rows), gradient(inputs.size());
    for (Size i = 0; i < rows; ++i) inputs[3*i+2] = 1.0;
    constexpr Size bad = 11;
    inputs[3*bad+2] = (std::numeric_limits<double>::max)();
    bool failed = false;
    try { plan.evaluate(w, inputs, rows, values, &gradient); }
    catch (const std::overflow_error&) { failed = true; }
    check(failed, "Lost overflow of a running input gradient");
    for (Size i = 0; i < rows; ++i) {
        if (i < bad) check(values[i] == 0 && gradient[3*i+1] == 512, "Wrong gradient prefix");
        else check(std::isnan(values[i]) && std::isnan(gradient[3*i+1]), "Published invalid gradient");
    }
    inputs[3*bad+2] = 1.0;
    plan.evaluate(w, inputs, rows, values, &gradient);
    for (Size i = 0; i < rows; ++i) check(gradient[3*i+1] == 512, "Stale input after retry");
}

// Disjoint runs of fresh inputs surround direct outputs, an unused
// input and a cancellation. A first writer can also be a branch.
void wideSeeds(af::Backend backend, af::Compilation mode) {
    constexpr Size n = 193;
    af::Recorder r;
    std::vector<af::Scalar> x;
    for (Size j = 0; j < n; ++j) x.push_back(r.input());
    auto sum = x.back() + (x[1] - x[1]);
    const auto active = x[0] > 0.0;
    for (Size j = 2; j+1 < n; ++j) {
        if (j == n/3) continue;
        if (j%3 == 0) sum += af::select(active, x[j], 0.0);
        else if (j%3 == 1) sum += x[j]*x[j];
        else sum += x[j]+x[j];
    }
    const auto f = r.finalizeAndReset({sum, x[0], x.back(), sum, x[0]});
    const af::Accelerator plan(f, backend, mode);
    if (plan.width() > 1) check(plan.mappingBytes() != 0, "Missing wide slot map");
    auto w = plan.createWorkspace();
    auto scalar = f.createWorkspace();
    Vec in(n*rows), d(in.size()), ref(in.size()), out(5*rows), y(out.size()), seed(out.size());
    for (Size pass = 0; pass < 3; ++pass) {
        for (Size i = 0; i < rows; ++i) {
            for (Size j = 0; j < n; ++j)
                in[n*i+j] = static_cast<double>((i+j+pass)%9)/4 - 1;
            seed[5*i] = pass == 1 ? -0.0 : 1.0;
            seed[5*i+1] = 2.0;
            seed[5*i+2] = 0.25;
            seed[5*i+3] = pass == 0 ? -0.5 : pass == 1 ? 0.0 : -2.0;
            seed[5*i+4] = -0.25;
        }
        af::evaluateBatchVjp(f, scalar, in, rows, y, seed, ref);
        plan.evaluateVjp(w, in, rows, out, seed, d);
        check(out == y && d == ref, "Stale or missing wide input adjoint");
        for (Size j = 0; j < d.size(); ++j)
            check(std::signbit(d[j]) == std::signbit(ref[j]), "Wrong wide input sign");
    }
}

// A forwarded sum can be stored directly. A first raw product must
// still be added to positive zero, even when only one term is active.
void coupons(af::Backend backend, af::Compilation mode) {
    constexpr Size count = 257, n = count + 2, rows = 19;
    af::Recorder r;
    auto balance = r.input();
    const auto growth = r.input();
    std::vector<af::Scalar> terms;
    for (Size k = 0; k < count; ++k) terms.push_back(r.input());
    for (Size k = 0; k < count; ++k) {
        const auto& payment = terms[k];
        balance = balance*growth + payment;
        if (k%3 == 1) balance = balance*growth + payment;
    }
    const auto f = r.finalizeAndReset({balance, balance, terms.back()});
    const af::Accelerator plan(f, backend, mode);
    if (plan.width() > 1) check(plan.mappingBytes() != 0, "Missing coupon map");
    auto w = plan.createWorkspace();
    auto scalar = f.createWorkspace();
    Vec in(n*rows), out(3*rows), y(out.size()), seed(out.size()), d(in.size()), ref(in.size());
    const double factors[]{-0.0, 0.0, 1.0, -1.0};
    for (Size pass = 0; pass < 3; ++pass) {
        for (Size i = 0; i < rows; ++i) {
            for (Size j = 0; j < n; ++j)
                in[n*i+j] = static_cast<double>((i+j+pass)%7)/8 - 0.5;
            in[n*i+1] = factors[(i+pass)%4];
            seed[3*i] = pass == 0 ? -1.0 : 1.0;
            seed[3*i+1] = pass == 2 ? -1.0 : 0.0;
            seed[3*i+2] = 0.25;
        }
        af::evaluateBatchVjp(f, scalar, in, rows, y, seed, ref);
        plan.evaluateVjp(w, in, rows, out, seed, d);
        check(out == y && d == ref, "Stale or missing coupon contribution");
        for (Size j = 0; j < d.size(); ++j)
            check(std::signbit(d[j]) == std::signbit(ref[j]), "Wrong coupon zero sign");
    }
}

// Cover every lane, both ends of a checked range and a scalar tail.
// Retry the same workspace after an overflow in each direction.
void scanOverflow(af::Backend backend, af::Compilation mode, bool reverse) {
    constexpr Size n = 131;
    const Size count = reverse ? 2*n : n;
    af::Recorder r;
    std::vector<af::Scalar> x;
    for (Size k = 0; k < count; ++k) x.push_back(r.input());
    af::Scalar total = 0.0;
    for (Size k = 0; k < n; ++k) {
        if (reverse) {
            const auto product = x[k]*x[k+n];
            total += product;
            total += product;
        } else {
            // The reciprocal of an infinite square would be a finite zero.
            total += 1.0/(x[k]*x[k]);
        }
    }
    const af::Accelerator a(r.finalizeAndReset(total), backend, mode);
    auto work = a.createWorkspace();
    Vec in(rows*count, 1.0), out(rows), grad(in.size());
    if (reverse)
        for (Size j = 0; j < rows; ++j)
            for (Size k = 0; k < n; ++k) in[j*count+k] = 0.0;
    const auto evaluate = [&] { a.evaluate(work, in, rows, out, reverse ? &grad : nullptr); };
    const auto verifyPrefix = [&](Size firstBad) {
        for (Size j = 0; j < rows; ++j) {
            check(j < firstBad ? out[j] == (reverse ? 0.0 : static_cast<double>(n)) : std::isnan(out[j]),
                    "Wrong value prefix or invalid suffix");
            if (reverse)
                for (Size k = 0; k < count; ++k)
                    check(j < firstBad ? grad[j*count+k] == (k < n ? 2.0 : 0.0)
                                         : std::isnan(grad[j*count+k]), "Wrong gradient prefix or invalid suffix");
        }
    };
    for (Size i = 0; i < 12; ++i) {
        const Size row = i == 11 ? rows-1 : 8+i%8;
        const Size column = i < 8 ? i : n-12+i;
        double& value = in[row*count+column+(reverse ? n : 0)];
        value = (std::numeric_limits<double>::max)();
        bool failed = false;
        try { evaluate(); }
        catch (const std::overflow_error&) { failed = true; }
        check(failed, "An overflowing intermediate was missed");
        verifyPrefix(row);
        value = 1.0;
        evaluate();
        verifyPrefix(rows);
    }
}

// Both alternatives of each indicator are constants. The adjoint of
// the sum can still overflow even with no derivative of either branch.
void reportFailure(af::Backend backend, af::Compilation mode) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    auto marks = af::select(x > 0.0, 1.0, 0.0);
    for (Size k = 1; k < 128; ++k)
        marks += af::select(x > static_cast<double>(k), 1.0, 0.0);
    const auto twice = marks + marks;
    const auto price = af::select(x > 1.0, x, -x);
    const auto f = r.finalizeAndReset({twice*y + price, marks, price});
    const af::Accelerator plan(f, backend, mode);
    auto w = plan.createWorkspace();
    Vec inputs(2*rows, -1.0), values(3*rows), gradient(inputs.size());
    const Size bad = 11;
    inputs[2*bad+1] = (std::numeric_limits<double>::max)();
    bool failed = false;
    try { plan.evaluate(w, inputs, rows, values, &gradient); }
    catch (const std::overflow_error&) { failed = true; }
    check(failed, "Lost nonfinite reporting seed");
    for (Size i = 0; i < rows; ++i) {
        if (i < bad) check(values[3*i] == 1 && gradient[2*i] == -1, "Wrong reporting prefix");
        else check(std::isnan(values[3*i]) && std::isnan(gradient[2*i+1]), "Incomplete reporting suffix");
        inputs[2*i] = i%2 ? 3.0 : -1.0;
        inputs[2*i+1] = 2.0;
    }
    plan.evaluate(w, inputs, rows, values, &gradient);
    for (Size i = 0; i < rows; ++i) {
        const auto positive = i%2 != 0;
        check(values[3*i] == (positive ? 15.0 : 1.0) && values[3*i+1] == (positive ? 3.0 : 0.0),
              "Incorrect reporting threshold");
        check(gradient[2*i] == (positive ? 1.0 : -1.0) && gradient[2*i+1] == (positive ? 6.0 : 0.0),
              "Stale indicator seed or skipped active selection");
    }
}

// Callbacks at both ends and between native spans must each see a live
// seed exactly once, including when a scaled exponential joins two gaps.
void gaps(af::Backend backend, af::Compilation mode, Size steps) {
    Size visits = 0;
    const af::CustomUnary identity([](double x) { return x; },
                                   [&](double) { ++visits; return 1.0; });
    af::Recorder r;
    const auto x = r.input(), t = r.input();
    auto y = identity(x);
    for (Size part = 0; part < 3; ++part) {
        for (Size k = 0; k < steps; ++k) y = y + x;
        if (part == 1) y = y + 1e300 * af::exp(-t);
        y = identity(y);
    }
    const auto f = r.finalizeAndReset({y, y});
    const af::Accelerator plan(f, backend, mode);
    if (plan.width() > 1)
        check((plan.mappingBytes() != 0) == (steps == 128), "Unexpected gap layout");
    auto work = plan.createWorkspace();
    Vec inputs(2*rows), values(2*rows), seeds(2*rows), gradients(2*rows);
    for (Size pass = 0; pass < 3; ++pass) {
        Size active = 0;
        for (Size i = 0; i < rows; ++i) {
            inputs[2*i] = 0.125;
            inputs[2*i+1] = pass == 1 && i%3 == 0 ? 760.0 : 695.0;
            seeds[2*i] = 2.0;
            seeds[2*i+1] = i%5 ? -1.0 : -2.0;
            if (i%5) ++active;
        }
        visits = 0;
        plan.evaluateVjp(work, inputs, rows, values, seeds, gradients);
        check(visits == 4*active, "Wrong number of interpreted pullbacks");
        for (Size i = 0; i < rows; ++i) {
            const double dx = i%5 ? static_cast<double>(3*steps + 1) : 0.0;
            check(gradients[2*i] == dx, "Lost a reverse span");
            if (i%5) {
                const double expected = -std::exp(std::log(1e300) - inputs[2*i+1]);
                check(std::abs(gradients[2*i+1]/expected - 1.0) < 1e-12,
                      "Wrong derivative in checked gap");
            } else check(gradients[2*i+1] == 0.0, "Stale seed in checked gap");
        }
    }
}

// An overflowing seed must reach a checked slot even after a long chain.
// The first two operations have a zero derivative, despite active inputs.
void hiddenOverflow(af::Backend backend, af::Compilation mode, bool quotient) {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    for (Size k = 0; k < 160; ++k) x = 0.5*x + 1.0;
    auto p = quotient ? x/x - 1.0 : x-x;
    for (Size k = 0; k < 160; ++k) {
        p = p*2.0;
        if (quotient) p = af::exp(af::log1p(p)) - 1.0;
    }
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
    const auto raw = model(), reduced = af::optimize(raw), adjacent = chains();
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            regions(target, mode);
            regionFailure(target, mode);
            verify(adjacent, target, mode);
            verify(raw, target, mode);
            verify(reduced, target, mode);
            inputOverflow(target, mode);
            wideSeeds(target, mode);
            coupons(target, mode);
            scanOverflow(target, mode, false);
            scanOverflow(target, mode, true);
            reportFailure(target, mode);
            gaps(target, mode, 4);
            gaps(target, mode, 128);
            hiddenOverflow(target, mode, true);
            hiddenOverflow(target, mode, false);
        }
    }
}
