#include "native.hpp"
#include <adjointforge/acceleration.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using namespace af::detail;
using Buffer = std::vector<double>;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void same(const Buffer& a, const Buffer& b) {
    check(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(double)) == 0,
          "Batched exponential changed results");
}

bool layout(Index lanes) {
    Graph g;
    g.inputs = 2;
    const auto x = g.append({Op::input, 0});
    auto sum = g.append({Op::input, 1});
    for (Index k = 0; k < 1200; ++k) {
        const auto arg = g.append({Op::mul, x, x});
        auto e = g.append({Op::unary, arg, 0, 0.0, Unary::exp});
        if (k%23 == 12) {
            const auto inner = g.append({Op::add, e, x});
            e = g.append({Op::unary, inner, 0, 0.0, Unary::exp});
        }
        sum = g.append({Op::add, sum, g.append({Op::mul, e, x})});
        if (k%37 == 0) sum = g.append({Op::unary, sum, 0, 0.0, Unary::sin});
    }
    const Program p(g, {sum});
    ReverseSlots slots;
    slots.prepare(p, lanes);
    slots.prepareValues(p, lanes);
    const auto plan = compileNative(p, lanes, Sweeps::firstOrder, &slots);
    if (!plan) return false;
    if (lanes == 2) {
        check(plan->exponentials.empty(), "Unexpected batch in direct value layout");
        return true;
    }
    check(!slots.values.empty() && !plan->exponentials.empty(), "Missing compact exponential batches");
    Index batched = 0, released = 0;
    for (const auto& batch : plan->exponentials) {
        const auto span = std::find_if(plan->forward.begin(), plan->forward.end(),
            [&](const Span& s) { return s.begin == batch.begin; });
        check(span != plan->forward.end() && span->run && batch.finish &&
              batch.offset > span->offset && batch.offset < plan->bytes && batch.offset%16 == 0,
              "Invalid native continuation");
        check((span->begin-p.inputs)/ReverseSlots::region == (span->end-1-p.inputs)/ReverseSlots::region,
              "Exponential crossed a reuse boundary");
        Index count = 0;
        std::vector<bool> dependent(span->end - span->begin, false);
        for (Index i = span->begin; i < span->end; ++i) {
            const auto& n = p.nodes[i];
            bool late = false;
            Program::operands(n, [&](Index id) {
                if (id >= span->begin && dependent[id-span->begin]) late = true;
            });
            if (n.op == Op::unary) {
                check(!late && n.unary == Unary::exp && count < batch.count,
                      "Crossed a dependency or a lane operation");
                const auto pair = batch.slots[count++];
                check(pair.argument == slots.primal(n.a) && pair.result == slots.primal(i),
                      "Wrong physical exponential slots");
                if (slots.temporary(n.a)) ++released;
                late = true;
            }
            dependent[i-span->begin] = late;
        }
        check(count == batch.count, "Missing grouped operation");
        batched += count;
    }
    check(released > 900, "Too many saved exponential arguments");
    check(batched > 900, "Unexpected fragmentation of independent expressions");
    return true;
}

// A literal between a weight and its exponential needs no reverse
// instruction. The whole pullback can share one register schedule.
void discounts(Index lanes) {
    if (lanes < 4) return;
    Graph graph;
    graph.inputs = 2;
    auto t = graph.append({Op::input, 0});
    const auto x = graph.append({Op::input, 1});
    constexpr Index steps = 1024;
    for (Index i = 0; i < steps; ++i) {
        t = graph.append({Op::unary, t, 0, 0.0, Unary::neg});
        t = graph.append({Op::unary, t, 0, 0.0, Unary::exp});
        const auto weight = graph.append({Op::constant, 0, 0, 0.1});
        t = graph.append({Op::mul, weight, t});
        t = graph.append({Op::add, t, x});
    }
    const Program p(graph, {t});
    ReverseSlots slots;
    slots.prepare(p, lanes);
    slots.prepareValues(p, lanes);
    const auto plan = compileNative(p, lanes, Sweeps::firstOrder, &slots);
    check(plan && plan->reverse.size() == 2, "Fragmented discount pullback");
    const auto bytes = plan->bytes - plan->reverse.front().offset;
    check(bytes <= steps*(lanes == 8 ? 55u : 41u), "Repeated unary seed stores");
    check(!exceedsArithmeticBudget(p, lanes, Sweeps::firstOrder, plan->bytes, &slots),
          "Incorrect discount budget");
}

// Mix independently discounted terms with dependent exponentials and
// interpreter boundaries. Keep a recoverable derivative on an underflow.
af::Function model() {
    af::Recorder r;
    const auto rate = r.input(), low = r.input(), high = r.input();
    auto sum = rate;
    for (Index j = 0; j < 800; ++j) {
        const double t = static_cast<double>(j%64 + 1)/32;
        auto term = af::exp(-t * (rate + t/16));
        if (j == 3) term = 1e300 * af::exp(low + rate);
        if (j == 5) term = 1e-300 * af::exp(high - rate);
        if (j%29 == 12) term = af::exp(-term * t);
        // An independent product immediately feeds a dependent sum.
        // Its physical slot crosses the transition to library math.
        const auto offset = rate*t;
        const auto adjusted = j%2 ? offset + term : term + offset;
        sum = sum + adjusted*t;
        if (j%53 == 51) sum = af::sin(sum);
    }
    return r.finalizeAndReset({sum, rate - sum, sum});
}

void prices(const af::Function& f, af::Backend backend, af::MathMode math) {
    const af::Accelerator jit(f, backend, af::Compilation::jit, math);
    const af::Accelerator reference(f, backend, af::Compilation::interpret, math);
    auto a = jit.createWorkspace(), b = reference.createWorkspace();
    auto only = jit.createWorkspace(af::WorkspaceMode::valuesOnly);
    const auto rows = 3*jit.width()+1;
    Buffer x(3*rows), seeds(3*rows), y(3*rows), g(x.size()), v(y.size()), d(g.size());
    for (Index pass = 0; pass < 3; ++pass) {
        for (Index i = 0; i < rows; ++i) {
            x[3*i] = static_cast<double>(i%7)/128;
            x[3*i+1] = !pass && i == 0 ? -760.0 : pass == 1 ? -700.0 : -695.0;
            x[3*i+2] = pass && i%5 == 0 ? 701.0 : 700.0;
            seeds[3*i] = 0.25;
            seeds[3*i+1] = -1;
            seeds[3*i+2] = static_cast<double>(i%3);
        }
        reference.evaluateVjp(b, x, rows, y, seeds, g);
        jit.evaluateVjp(a, x, rows, v, seeds, d);
        same(y, v);
        same(g, d);
        if (!pass) check(g[1] != 0, "Scaled derivative was not exercised");
        jit.evaluate(only, x, rows, v);
        same(y, v);
    }
}

// A repeated argument doubles the work of rebuilding its expression.
// Four doublings cost 15 additions. Adding a negation fits the budget,
// but one further operation must keep the original argument instead.
void recoveryBounds(Index lanes) {
    if (lanes < 4) return;
    Graph graph;
    graph.inputs = 1;
    const auto x = graph.append({Op::input, 0});
    auto a = x;
    for (Index i = 0; i < 4; ++i) a = graph.append({Op::add, a, a});
    a = graph.append({Op::unary, a, 0, 0.0, Unary::neg});
    auto sum = graph.append({Op::unary, a, 0, 0.0, Unary::exp});
    const auto b = graph.append({Op::sub, a, x});
    sum = graph.append({Op::add, sum, graph.append({Op::unary, b, 0, 0.0, Unary::exp})});
    while (graph.nodes.size() < ReverseSlots::region + graph.inputs)
        sum = graph.append({Op::add, sum, x});
    const auto boundary = sum;
    sum = graph.append({Op::unary, sum, 0, 0.0, Unary::exp});
    const auto exported = graph.append({Op::mul, x, x});
    sum = graph.append({Op::add, sum, graph.append({Op::unary, exported, 0, 0.0, Unary::exp})});
    while (graph.nodes.size() < 5000) sum = graph.append({Op::add, sum, x});
    const Program p(graph, {sum, exported});
    ReverseSlots layout;
    layout.prepare(p, lanes);
    layout.prepareValues(p, lanes);
    check(layout.temporary(a), "Short exponential argument was retained");
    check(!layout.temporary(b), "Exceeded the recovery work limit");
    check(!layout.temporary(boundary), "Discarded a cross-region operand");
    check(!layout.temporary(exported), "Discarded an exported argument");
}

// Force a later region to reuse the first argument's slot. At -760,
// the recorded exponential is zero but the weighted derivative survives.
// The second exponent uses a repeated expression beyond the work limit.
void recoverTiny(af::Backend backend, af::MathMode math) {
    af::Recorder r;
    const auto u = r.input(), v = r.input(), x = r.input();
    const auto arg = -((u-0.25)/2.0)*2.0;
    const auto first = 1e300*af::exp(arg);
    auto sum = x;
    for (Index k = 0; k < 900; ++k) {
        sum = sum + af::exp(-(x*x + x)*0.125);
        if (k%225 == 224) sum = af::sin(sum); // Separate native pullbacks.
    }
    auto doubled = -v/32.0;
    for (Index k = 0; k < 5; ++k) doubled = doubled + doubled;
    const auto second = 1e300*af::exp(doubled);
    const auto f = r.finalizeAndReset({first, second, sum, first});
    const af::Accelerator jit(f, backend, af::Compilation::jit, math);
    auto scalar = f.createWorkspace();
    auto work = jit.createWorkspace();
    const auto rows = 2*jit.width()+1;
    Buffer inputs(3*rows), seeds(4*rows), y(4*rows), g(3*rows), ref(y), grad(g);
    // Visit each end separately, both ends and neither on one workspace.
    for (Index pass = 0; pass < 4; ++pass) {
        const bool start = pass == 0 || pass == 2, end = pass == 1 || pass == 2;
        for (Index i = 0; i < rows; ++i) {
            const double tiny = i%2 ? 700.0 : 760.0;
            const double normal = i%2 ? std::nextafter(700.0, 0.0) : 695.0;
            inputs[3*i] = (start ? tiny : normal) + 0.25;
            inputs[3*i+1] = end ? tiny : normal;
            inputs[3*i+2] = static_cast<double>(i+1)/128;
            seeds[4*i] = 0.25;
            seeds[4*i+1] = -1;
            seeds[4*i+2] = 0.5;
            seeds[4*i+3] = 0.5;
        }
        af::evaluateBatchVjp(f, scalar, inputs, rows, ref, seeds, grad);
        jit.evaluateVjp(work, inputs, rows, y, seeds, g);
        check((y[0] == 0) == start && (y[1] == 0) == end, "Wrong rounded price");
        for (Index i = 0; i < rows; ++i) {
            check(std::abs(g[3*i+2] - grad[3*i+2]) < 1e-10*(1.0+std::abs(grad[3*i+2])),
                  "Unaffected span disagrees with scalar replay");
            for (Index k = 3*i; k < 3*i+2; ++k)
                check(grad[k] != 0 && std::abs(g[k]/grad[k]-1.0) < 1e-12,
                      "Scaled derivative disagrees with scalar replay");
        }
    }
}

void failure(af::Backend backend) {
    af::Recorder r;
    const auto x = r.input(), other = r.input();
    auto y = other;
    for (Index i = 0; i < 800; ++i) {
        // Both a negative infinite argument and a positive infinite
        // exponential can be hidden by a finite final value.
        auto arg = i == 3 ? -2.0*x : 0.001*other;
        y = y + 1.0/(1.0 + af::exp(arg));
    }
    const af::Accelerator jit(r.finalizeAndReset(y), backend, af::Compilation::jit, af::MathMode::vectorExp);
    auto w = jit.createWorkspace();
    constexpr Index rows = 25, bad = 11;
    Buffer x0(2*rows), y0(rows);
    for (double input : {-400.0, (std::numeric_limits<double>::max)()}) {
        x0[2*bad] = input;
        bool failed = false;
        try { jit.evaluate(w, x0, rows, y0); }
        catch (const std::overflow_error&) { failed = true; }
        check(failed, "Lost nonfinite intermediate in exponential group");
        for (Index k = 0; k < rows; ++k)
            check(k < bad ? y0[k] == 400.0 : std::isnan(y0[k]), "Wrong failure prefix");
        x0[2*bad] = 0;
        jit.evaluate(w, x0, rows, y0);
        check(y0 == Buffer(rows, 400.0), "Failed to recover after exponential overflow");
    }
}
} // namespace

int main() {
    const auto f = model();
    bool tested = false;
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        const Index width = target == af::Backend::sse2 ? 2 : target == af::Backend::avx2 ? 4 : 8;
        if (!layout(width)) return 77;
        discounts(width);
        recoveryBounds(width);
        for (auto math : {af::MathMode::standard, af::MathMode::vectorExp, af::MathMode::vectorMath}) {
            prices(f, target, math);
            recoverTiny(target, math);
        }
        failure(target);
        tested = true;
    }
    return tested ? 0 : 77;
}
