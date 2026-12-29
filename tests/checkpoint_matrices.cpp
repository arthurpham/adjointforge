#include "custom_model.hpp"
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/second_order.hpp>
#include <adjointforge/serialization.hpp>
#include <adjointforge/sparse.hpp>
#include <algorithm>
#include <cmath>
#include <random>

namespace {
using namespace custom_test;
using Invalid = std::invalid_argument;

bool same(const Data& a, const Data& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](double x, double y) {
        return x == y && std::signbit(x) == std::signbit(y);
    });
}

void compare(const af::Function& f, const Data& x) {
    const auto n = f.inputCount(), m = f.outputCount();
    auto ordinary = f.createWorkspace();
    ordinary.setInputs(x);
    f.forward(ordinary);
    Data y(m), jac(n*m), hess(n*n);
    for (Index i = 0; i < m; ++i) y[i] = ordinary.value(i);
    f.jacobian(ordinary, jac);
    const af::SecondOrder second(f);
    auto full = second.createWorkspace();
    for (Index block : {0u, 1u, 2u, 5u, 1000000u}) {
        const af::CheckpointPlan plan(f, block);
        const auto copy = plan;
        auto w = plan.createWorkspace();
        auto h = plan.createHvpWorkspace();
        Data values(m), output(n*m), matrix(n*n);
        copy.jacobian(w, x, values, output);
        check(same(values, y) && same(output, jac), "Checkpoint Jacobian mismatch");
        for (Index i = 0; i < m; ++i) {
            second.hessian(full, x, hess, i);
            copy.hessian(h, x, matrix, i);
            check(same(matrix, hess), "Checkpoint Hessian mismatch");
        }
    }
}

void shapes() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), z = r.input();
    (void)r.input();
    const auto t = af::fma(x, y, x), p = af::normal_cdf(x*y);
    const auto a = af::select(x < y, t + p, af::log1p(af::exp(z*t)));
    const auto f = r.finalize({a, (af::max)(t,z), p, x, a, -0.0, af::hypot(a,z)});
    for (const auto& model : {f, af::optimize(f), af::deserialize(af::serialize(f))}) {
        compare(model, {-0.75, 0.25, 1.0, 3});
        compare(model, {0.5, -0.25, -1.0, -4});
    }
    compare(custom_test::model(), {1,2});
    compare(af::Recorder{}.finalize({-0.0,2.0}), {});

    af::Recorder wide;
    std::vector<af::Scalar> args;
    for (unsigned i = 0; i < 257; ++i) args.push_back(wide.input());
    compare(wide.finalize({args[1]*args.back(),args[0]}), Data(257, 2));
}

void randomized() {
    // Smooth mixed partials can round differently across columns. Match
    // the reference orientation without assuming bitwise symmetry.
    std::minstd_rand rng(77);
    for (unsigned trial = 0; trial < 24; ++trial) {
        af::Recorder r;
        const auto x = r.input(), y = r.input(), z = r.input();
        std::vector<af::Scalar> terms{x,y,z};
        const auto q = quadratic();
        auto sum = x;
        for (unsigned i = 0; i < 128; ++i) {
            const auto a = terms[rng()%terms.size()];
            const auto b = terms[rng()%terms.size()];
            switch (rng()%6) {
            case 0: sum = af::sin(a*sum); break;
            case 1: sum = af::atan(af::fma(a,b,sum)); break;
            case 2: sum = af::select(a < b, sum*0.5+a, b-sum*0.25); break;
            case 3: sum = af::normal_cdf(q(sum,a)*0.1); break;
            case 4: sum = af::log1p(sum*sum)*0.25; break;
            default: sum = af::tanh(a+sum/(b*b+1.5)); break;
            }
            terms.push_back(sum);
        }
        compare(r.finalize({sum,terms[50],sum*x+y*z}), {0.25,-0.75,1.25});
    }
}

void limits() {
    // The full matrix would overflow the Win32 count. Reject it before
    // touching the empty destination, including when n*n wraps to zero.
    af::Recorder r;
    std::vector<af::Scalar> x;
    constexpr Index n = 65536;
    for (Index i = 0; i < n; ++i) x.push_back(r.input());
    const af::CheckpointPlan p(r.finalize(x));
    auto w = p.createWorkspace();
    auto h = p.createHvpWorkspace();
    Data inputs(n), values(n, 2), empty;
    auto jacobian = [&] { p.jacobian(w, inputs, values, empty); };
    auto hessian = [&] { p.hessian(h, inputs, empty); };
    if (n > empty.max_size()/n) {
        rejects<std::length_error>(jacobian);
        rejects<std::length_error>(hessian);
    } else {
        rejects<Invalid>(jacobian);
        rejects<Invalid>(hessian);
    }
    check(values == Data(n, 2), "Matrix dimension check changed values");
}

void reuse() {
    unsigned calls = 0;
    af::CustomUnary sq([&](double x) { ++calls; return x*x; },
                       [](double x) { return 2*x; }, [](double) { return 2.0; });
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto t = sq(x);
    const auto f = r.finalize({t, t+y, t*y});
    for (Index block : {1u, 10u}) {
        const af::CheckpointPlan plan(f, block);
        auto w = plan.createWorkspace();
        auto h = plan.createHvpWorkspace();
        Data values(3), jacobian(6), matrix(4);
        calls = 0;
        plan.jacobian(w, {3,2}, values, jacobian);
        check(calls == (block == 1 ? 4u : 1u) && values == Data{9,11,18} &&
              jacobian == Data{6,0,6,1,12,9}, "Jacobian checkpoint reuse");
        calls = 0;
        plan.hessian(h, {3,2}, matrix, 2);
        check(matrix == Data{4,6,6,0} && (block == 1 || calls == 1), "Single-block primal reuse");
        plan.hessian(h, {7,8}, matrix, 2);
        check(matrix == Data{16,14,14,0}, "Stale Hessian point");
    }
}

void inactiveBlocks() {
    // The second output occupies 23 consecutive nodes, including a
    // suffix of the first block. Count evaluations of the pure value.
    unsigned calls = 0;
    const af::CustomUnary step([&](double v) {
        ++calls;
        if (v < 0) throw std::domain_error("Negative step");
        return v+1;
    }, [](double) { return 1.0; }, [](double) { return 0.0; });
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto twice = x+x;
    const auto square = twice*twice;
    auto q = y;
    for (unsigned i = 0; i < 23; ++i) q = step(q);
    const auto f = r.finalize({square, q});
    for (Index width : {1u, 3u, 4u, 7u, 13u, 25u}) {
        const af::CheckpointPlan plan(f, width);
        auto w = plan.createWorkspace();
        auto h = plan.createHvpWorkspace();
        Data values(2), g(2), product(2);
        calls = 0;
        plan.evaluateBatch(w, {2,5}, 1, values, g);
        check(calls == 23 && values == Data{16,28} && g == Data{16,0}, "Inactive gradient suffix");
        calls = 0;
        plan.evaluateBatchVjp(w, {-0.0,1}, 1, values, {-0.0,0.0}, g);
        check(calls == 23 && same(g, Data{0,0}), "Inactive weighted pullback");
        calls = 0;
        plan.evaluateBatchVjp(w, {2,5}, 1, values, {2,-0.0}, g);
        check(calls == 23 && g == Data{32,0}, "Weighted prefix");

        // The intermediate has no first adjoint at x=0. Its directional
        // adjoint still needs to reach x, even across a block boundary.
        calls = 0;
        const double value = plan.evaluateHvp(h, {0,2}, {3,7}, g, product);
        check(calls == 23 && value == 0 && same(g, Data{0,0}) && product == Data{24,0},
              "Lost curvature at a stationary point");
        rejects<std::domain_error>([&] { plan.evaluateHvp(h, {2,-1}, {1,0}, g, product); });
        check(plan.evaluateHvp(h, {3,2}, {5,-1}, g, product, 1) == 25 &&
              g == Data{0,1} && product == Data{0,0}, "Changed active suffix");
        Data matrix(4);
        plan.jacobian(w, {3,6}, values, matrix);
        check(values == Data{36,29} && matrix == Data{24,0,0,1}, "Reused truncated block");
    }

    // One color reaches q, while the other reaches a later node that
    // uses only x. The second sweep must not reconstruct q.
    const auto grouped = r.finalize({twice, q, twice*twice});
    const af::SparseJacobian sparse(grouped);
    auto w = af::CheckpointPlan(grouped, 1).createWorkspace();
    Data yout(3), entries(sparse.nonzeros());
    calls = 0;
    sparse.evaluate(w, {2,5}, yout, entries);
    check(calls == 46 && yout == Data{4,28,16} && entries == Data{2,1,16}, "Sparse block pruning");
}

void failures() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto f = r.finalize({x*y, af::sqrt(y)});
    const af::CheckpointPlan p(f, 1);
    auto old = p.createWorkspace();
    auto w = std::move(old);
    auto h = p.createHvpWorkspace();
    auto foreign = af::CheckpointPlan(f, 1).createHvpWorkspace();
    Data point{1,2}, values(2,7), matrix(4,8), bad(1);
    const auto inf = (std::numeric_limits<double>::infinity)();
    rejects<Invalid>([&] { p.jacobian(old, point, values, matrix); });
    rejects<Invalid>([&] { p.jacobian(w, point, point, matrix); });
    rejects<Invalid>([&] { p.jacobian(w, point, values, bad); });
    rejects<Invalid>([&] { p.hessian(foreign, point, matrix); });
    rejects<Invalid>([&] { p.hessian(h, point, bad); });
    rejects<std::out_of_range>([&] { p.hessian(h, point, matrix, 2); });
    rejects<std::domain_error>([&] { p.jacobian(w, {inf,1}, values, matrix); });
    rejects<std::domain_error>([&] { p.hessian(h, {1,inf}, matrix); });
    check(values == Data(2,7) && matrix == Data(4,8) && point == Data{1,2}, "Preflight wrote data");

    auto missing = [](const Data& d) {
        return std::all_of(d.begin(), d.end(), [](double v) { return std::isnan(v); });
    };
    rejects<std::domain_error>([&] { p.jacobian(w, {2,0}, values, matrix); });
    check(missing(values) && missing(matrix), "Partial Jacobian escaped");
    p.jacobian(w, {2,4}, values, matrix);
    check(values == Data{8,2} && matrix == Data{4,2,0,0.25}, "Jacobian recovery");
    p.hessian(h, {2,0}, matrix);
    check(matrix == Data{0,1,1,0}, "Singular unselected derivative");
    rejects<std::domain_error>([&] { p.hessian(h, {2,0}, matrix, 1); });
    check(missing(matrix), "Failed Hessian retained data");

    // The first direction succeeds, but curvature overflows in column two.
    const double scale = (std::numeric_limits<double>::max)();
    af::CustomUnary stiff([scale](double v) { return 0.5*scale*v*v; },
                          [scale](double v) { return scale*v; }, [scale](double) { return scale; });
    const af::CheckpointPlan overflow(r.finalize({x + 2.0*stiff(y), x*y}));
    auto hw = overflow.createHvpWorkspace();
    Data g(2), hv(2);
    overflow.evaluateHvp(hw, {1,0}, {1,0}, g, hv);
    rejects<std::overflow_error>([&] { overflow.hessian(hw, {1,0}, matrix); });
    check(missing(matrix), "Partial Hessian escaped");
    overflow.hessian(hw, {1,0}, matrix, 1);
    check(matrix == Data{0,1,1,0}, "Hessian recovery");

    af::Recorder constants;
    const af::CheckpointPlan invalid(constants.finalize(af::log(constants.constant(-1))));
    auto hc = invalid.createHvpWorkspace();
    Data empty;
    rejects<std::domain_error>([&] { invalid.hessian(hc, {}, empty); });
}
} // namespace

int main() {
    shapes();
    randomized();
    limits();
    reuse();
    inactiveBlocks();
    failures();
}
