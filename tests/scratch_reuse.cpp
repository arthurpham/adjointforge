#include <adjointforge/parallel.hpp>
#include <adjointforge/reduction.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Vec = std::vector<double>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double a, double b) {
    check(std::abs(a-b) <= 1e-11*(1.0+std::abs(b)), "Scratch reuse changed a result");
}

template<class Run>
void fails(Run run) {
    try { run(); }
    catch (const std::domain_error&) { return; }
    throw std::runtime_error("Missing failure at scalar tail");
}

af::Function model() {
    af::Recorder r;
    const auto a = r.input(), b = r.input(), x = r.input();
    // Early literals, a sign flip and a passive tangent must survive
    // transitions in both directions. Keep a late use of the first term.
    const auto start = -a * 2.25 + 0.125*b + af::log1p(b);
    auto p = start;
    for (Size k = 0; k < 128; ++k)
        p = p*0.5 + b*0.125 + static_cast<double>(1+k%7)/8;
    const auto root = af::select(x > 0, af::sqrt(x), 0.0);
    return r.finalizeAndReset({start*p + root, -start, 3.25});
}

// Begin with just a tail, then a single vector, then activate all workers.
// Repeat in reverse order. Constants can occur inside native tangent spans.
void activate(const af::Function& f, const af::HvpAccelerator& all) {
    const auto plan = all.firstOrder();
    const auto jvp = all.jvp();
    const auto lanes = all.width();
    af::ParallelEvaluator prices(plan, 4, af::WorkspaceMode::valuesOnly, 1);
    af::ParallelEvaluator reverse(plan, 4, af::WorkspaceMode::valuesAndGradients, 1);
    af::ParallelJvpEvaluator directions(jvp, 4, 1);
    af::ParallelHvpEvaluator second(all, 4, 1);

    const Vec point{1.25, 0.75, 4}, direction{1,-2,3};
    auto ref = f.createWorkspace();
    ref.setInputs(point);
    f.forward(ref);
    const af::SecondOrder scalar(f);
    auto sw = scalar.createWorkspace();
    Vec expected(3), gradient(3), product(3), matrix(9), dense(9);
    f.jvp(ref, direction, expected);
    scalar.evaluate(sw, point, direction, gradient, product);
    scalar.hessian(sw, point, matrix);
    auto h = all.createWorkspace();
    all.hessian(h, point, dense);
    for (Size k = 0; k < 9; ++k) near(dense[k], matrix[k]);

    for (Size rows : {Size{0}, Size{1}, lanes, 2*lanes, 5*lanes+1, 4*lanes, lanes, Size{1}}) {
        Vec x, d;
        for (Size i = 0; i < rows; ++i) {
            x.insert(x.end(), point.begin(), point.end());
            d.insert(d.end(), direction.begin(), direction.end());
        }
        Vec y(x.size()), a(x.size()), g(x.size()), b(x.size()), t(x.size());
        Vec values(rows), adj(x.size()), products(x.size());
        prices.evaluate(x, rows, y);
        reverse.evaluate(x, rows, a, &g);
        directions.evaluate(x, d, rows, b, t);
        second.evaluate(x, d, rows, values, adj, products);
        for (Size k = 0; k < x.size(); ++k) {
            const Size c = k%3;
            near(y[k], ref.value(c));
            near(a[k], ref.value(c));
            near(b[k], ref.value(c));
            near(g[k], gradient[c]);
            near(t[k], expected[c]);
            near(values[k/3], ref.value(0));
            near(adj[k], gradient[c]);
            near(products[k], product[c]);
        }
    }
}

void exercise(const af::Function& f, af::Backend target, af::Compilation mode) {
    const af::Accelerator plan(f, target, mode);
    const af::JvpAccelerator forward(f, target, mode);
    const af::HvpAccelerator hessian(f, target, mode);
    activate(f, hessian);
    const af::SecondOrder scalar(f);
    auto w = plan.createWorkspace();
    auto lean = plan.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto j = forward.createWorkspace();
    auto h = hessian.createWorkspace();
    auto sw = scalar.createWorkspace();
    auto ref = f.createWorkspace();
    const auto lanes = plan.width();
    const auto packed = (f.nodeCount() + (plan.compiled() ? 1u : 0u))*lanes*sizeof(double);
    check(plan.workspaceBytes(af::WorkspaceMode::valuesOnly) == packed, "Excess value storage");
    check(forward.workspaceBytes() == 16*lanes*(f.nodeCount() + (forward.compiled() ? 1u : 0u)),
          "Excess JVP storage");
    check(hessian.workspaceBytes() == 16*lanes*(2*f.nodeCount() + (hessian.compiled() ? 1u : 0u)),
          "Excess HVP storage");

    // Warm up, poison the end of a scalar pass, then reuse every workspace.
    const auto badRows = lanes+1;
    Vec bad(3*badRows, 1.0), dir(bad.size(), 1), y(bad.size()), g(y.size()), t(y.size()), z(badRows);
    bad.back() = -1;
    fails([&] { plan.evaluate(w, bad, badRows, y, &g); });
    fails([&] { plan.evaluate(lean, bad, badRows, y); });
    fails([&] { forward.evaluate(j, bad, dir, badRows, y, t); });
    fails([&] { hessian.evaluate(h, bad, dir, badRows, z, g, t); });
    check(std::isnan(y.back()) && std::isnan(t.back()) && std::isnan(z.back()) &&
          std::isfinite(z[lanes-1]), "Invalid failure suffix");

    // A scalar price call after a scalar gradient must preserve the larger
    // high water mark until the next complete vector.
    const Vec one{1.25, 0.75, 4};
    Vec price(3);
    plan.evaluate(w, one, 1, price);
    for (Size rows : {2*lanes, Size{1}, Size{0}, 2*lanes+1, 3*lanes}) {
        Vec x, d;
        for (Size i = 0; i < rows; ++i) {
            // A singular derivative on the unused arm can force scalar
            // replay of the first block before later blocks use SIMD.
            x.insert(x.end(), {0.5+0.125*i, 1.25, i == 0 ? 0.0 : 4.0});
            d.insert(d.end(), {1,-2,3});
        }
        Vec prices(x.size()), values(x.size()), gradients(x.size()), jvp(x.size()), tangents(x.size());
        Vec selected(rows), adj(x.size()), products(x.size());
        plan.evaluate(lean, x, rows, prices);
        plan.evaluate(w, x, rows, values, &gradients);
        forward.evaluate(j, x, d, rows, jvp, tangents);
        hessian.evaluate(h, x, d, rows, selected, adj, products);
        for (Size i = 0; i < rows; ++i) {
            const auto k = 3*i;
            const Vec point{x[k], x[k+1], x[k+2]}, direction{1,-2,3};
            Vec gradient(3), product(3), tangent(3);
            near(selected[i], scalar.evaluate(sw, point, direction, gradient, product));
            ref.setInputs(point);
            f.forward(ref);
            f.jvp(ref, direction, tangent);
            for (Size c = 0; c < 3; ++c) {
                near(values[k+c], ref.value(c));
                near(prices[k+c], ref.value(c));
                near(jvp[k+c], ref.value(c));
                near(tangents[k+c], tangent[c]);
                near(gradients[k+c], gradient[c]);
                near(adj[k+c], gradient[c]);
                near(products[k+c], product[c]);
            }
        }
        Vec dense(9), expected(9);
        hessian.hessian(h, one, dense);
        scalar.hessian(sw, one, expected);
        for (Size i = 0; i < 9; ++i) near(dense[i], expected[i]);
    }

    // One worker must rebroadcast the shared inputs inside a chunk when
    // a scalar tail overwrites the preceding group's packed values.
    constexpr Size groups = 7;
    const Size rows = groups*(lanes+1);
    af::LoopReducer reducer(plan, 2, {groups, 1, 0});
    Vec draws(rows, 4), sums(3), adj(2), partials(groups*3), bars(groups*2);
    const af::ReductionResult out{{sums.data(), 3}, {adj.data(), 2},
                                  {partials.data(), partials.size()}, {bars.data(), bars.size()}};
    draws.back() = -1;
    fails([&] { reducer.reduce(rows, {one.data(), 2}, {draws.data(), rows}, out); });
    draws.back() = 4;
    reducer.reduce(rows, {one.data(), 2}, {draws.data(), rows}, out);
    ref.setInputs(one);
    f.forward(ref);
    f.reverse(ref);
    for (Size i = 0; i < groups; ++i) {
        for (Size k = 0; k < 3; ++k) near(partials[3*i+k], (lanes+1)*ref.value(k));
        for (Size k = 0; k < 2; ++k) near(bars[2*i+k], (lanes+1)*ref.gradient(k));
    }
}
} // namespace

int main() {
    const auto f = model();
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512})
        if (af::isAvailable(target))
            for (auto mode : {af::Compilation::interpret, af::Compilation::jit})
                exercise(f, target, mode);
}
