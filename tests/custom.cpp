#include "custom_model.hpp"
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/second_order.hpp>
#include <adjointforge/serialization.hpp>
#include <adjointforge/sparse.hpp>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace {
using namespace custom_test;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void replay(const af::Function& f) {
    const Data point{1,2}, direction{2,-1};
    const Reference ref(1,2,2,-1);
    check(f.customFunctionCount() == 2, "Distinct custom rules");
    auto w = f.createWorkspace();
    w.setInputs(point);
    f.forward(w);
    for (Index i = 0; i < ref.values.size(); ++i)
        check(w.value(i) == ref.values[i], "Custom primal");
    f.reverse(w);
    check(Data{w.gradient(0), w.gradient(1)} == ref.gradient, "Custom gradient");
    f.reverse(w, {0, 0, 1, 2, -3});
    check(w.gradient(0) == -40 && w.gradient(1) == 44, "Weighted custom pullback");
    Data values(5), changes(5), g(2), product(2), matrix(4);
    f.jvp(w, direction, changes);
    check(changes == ref.tangents, "Custom JVP");

    const af::SecondOrder second(f);
    auto h = second.createWorkspace();
    second.hessian(h, point, matrix);
    check(matrix == ref.matrix, "Custom dense Hessian");
    check(second.evaluate(h, point, direction, g, product) == ref.values[0] &&
          g == ref.gradient && product == ref.product, "Custom HVP");
    second.evaluate(h, point, direction, g, product, 4);
    check(g == Data{16,0} && product == Data{32,0}, "Repeated argument curvature");
    second.evaluate(h, point, direction, g, product, 3);
    check(g == Data{0,22} && product == Data{0,-8}, "Passive argument curvature");

    const af::CheckpointPlan blocks(f, 1);
    auto dual = blocks.valuePlan().createJvpWorkspace();
    blocks.valuePlan().evaluateJvp(dual, point, direction, values, changes);
    check(values == ref.values && changes == ref.tangents, "Compact custom JVP");
    auto reverse = blocks.createWorkspace();
    blocks.evaluateBatch(reverse, point, 1, values, g);
    check(g == ref.gradient, "Checkpoint custom gradient");
    auto hvp = blocks.createHvpWorkspace();
    const auto value = blocks.evaluateHvp(hvp, point, direction, g, product);
    check(value == ref.values[0] && g == ref.gradient && product == ref.product, "Checkpoint custom HVP");

    const af::SparseJacobian sparse(f);
    auto sw = sparse.createWorkspace();
    Data entries(sparse.nonzeros());
    sparse.evaluate(sw, point, values, entries);
    check(values == ref.values && sparse.rowOffsets() == std::vector<Index>{0,2,4,5,6,7} &&
          sparse.columnIndices() == std::vector<Index>{0,1,0,1,0,1,0} &&
          entries == Data{194,457,8,19,8,22,16}, "Custom sparsity and values");
    rejects<std::invalid_argument>([&] { (void)af::serialize(f); });
}

void ownership() {
    std::weak_ptr<const double> retained, unused;
    {
        const auto f = [&] {
            auto a = std::make_shared<const double>(2.0);
            auto b = std::make_shared<const double>(7.0);
            retained = a;
            unused = b;
            auto scaled = [](const std::shared_ptr<const double>& scale) {
                return af::CustomUnary([scale](double x) { return *scale*x; },
                                       [scale](double) { return *scale; });
            };
            const auto one = scaled(a), copy = one, other = scaled(b);
            af::Recorder r;
            const auto x = r.input();
            (void)other(x);
            const auto original = r.finalize({one(x), copy(x), curve(2)(x), curve(3)(x)});
            const auto reduced = af::optimize(original);
            check(original.nodeCount() == 5 && reduced.nodeCount() == 4 &&
                  reduced.customFunctionCount() == 3, "Rule identity in common expressions");
            return reduced;
        }();
        check(!retained.expired() && unused.expired(), "Snapshot retained the wrong captures");
        auto w = f.createWorkspace();
        w.setInputs({2});
        f.forward(w);
        check(w.value() == 4 && w.value(1) == 4 && w.value(2) == 6 && w.value(3) == 8,
              "Callback outlived recorder");
        f.reverse(w, {1,1,1,1});
        check(w.gradient(0) == 13, "Aliased callbacks");
    }
    check(retained.expired(), "Lost callback lifetime");
}

void passive() {
    const auto u = curve();
    const auto q = quadratic();
    check(u(2) == 4 && q(1,2) == 23, "Passive double evaluation");
    af::Recorder a, b;
    const auto x = a.input(), y = b.input();
    rejects<std::invalid_argument>([&] { (void)q(x,y); });
    rejects<std::domain_error>([&] { (void)q(1,missing); });
    rejects<std::invalid_argument>([] { af::CustomUnary bad({}, [](double) { return 0.; }); });
    rejects<std::invalid_argument>([] { af::CustomUnary bad([](double) { return 0.; }, {}); });
    rejects<std::invalid_argument>([] { Binary bad([](double, double) { return 0.; }, {}); });
    const auto f = a.finalize({u(af::Scalar(2)), q(af::Scalar(1),2.), u(a.constant(2))});
    check(f.customFunctionCount() == 1, "Passive Scalar called a live rule");
    const auto reduced = af::optimize(f);
    check(reduced.customFunctionCount() == 0, "Constant folding retained a callback");
    const auto saved = af::deserialize(af::serialize(reduced));
    auto w = saved.createWorkspace();
    w.setInputs({0});
    saved.forward(w);
    check(w.value() == 4 && w.value(1) == 23 && w.value(2) == 4, "Folded passive values");
}

void contracts() {
    af::Recorder r;
    const auto x = r.input();
    const af::CustomUnary first([](double a) { return a*a; }, [](double a) { return 2*a; });
    const auto f = r.finalize({first(x), x*x});
    const af::SecondOrder second(f);
    auto w = second.createWorkspace();
    Data g(1), h(1);
    rejects<std::logic_error>([&] { second.evaluate(w, {2}, {3}, g, h); });
    check(std::isnan(g[0]) && std::isnan(h[0]), "Missing second derivative must invalidate HVP");
    second.evaluate(w, {2}, {3}, g, h, 1);
    check(g[0] == 4 && h[0] == 6, "Unselected first-order rule");
    const af::CustomUnary bad([](double a) { return a; },
                              [](double) { return missing; }, [](double) { return 1.; });
    const auto singular = r.finalize(af::select(x > 0.0, x*x, bad(x)));
    auto s = singular.createWorkspace();
    s.setInputs({-1});
    singular.forward(s);
    rejects<std::domain_error>([&] { singular.reverse(s); });
    rejects<std::logic_error>([&] { (void)s.gradient(0); });
    rejects<std::domain_error>([&] { singular.jvp(s, {1}, h); });
    s.setInputs({1});
    singular.forward(s);
    singular.reverse(s);
    check(s.gradient(0) == 2, "Inactive custom derivative");
    const af::CustomUnary invalid([](double) { return missing; }, [](double) { return 0.; });
    rejects<std::domain_error>([&] { (void)invalid(1.0); });
    const af::CustomUnary overflow([](double a) { return a; }, [](double) { return 1.; },
                                   [](double) { return std::numeric_limits<double>::infinity(); });
    const af::SecondOrder broken(r.finalize(overflow(x)));
    auto scratch = broken.createWorkspace();
    rejects<std::overflow_error>([&] { broken.evaluate(scratch, {2}, {1}, g, h); });
}

void repeated() {
    for (const auto& test : repeatedCases()) {
        const auto f = af::optimize(repeatedModel(test));
        const af::SecondOrder second(f);
        const af::CheckpointPlan plan(f, 1);
        auto w = second.createWorkspace();
        auto h = plan.createHvpWorkspace();
        const Data x{0}, d{test.direction};
        Data g(1), p(1);
        check(second.evaluate(w, x, d, g, p) == 0 && g[0] == 0 && p[0] == test.expected,
              "Repeated custom curvature");
        check(plan.evaluateHvp(h, x, d, g, p) == 0 && g[0] == 0 && p[0] == test.expected,
              "Repeated checkpointed curvature");
        if (test.direction == 1) {
            second.hessian(w, x, p);
            check(p[0] == test.expected, "Repeated dense curvature");
        }
    }
}

void weighted() {
    for (const auto& test : weightedCases()) {
        const auto f = weightedModel(test);
        const af::SecondOrder model(f);
        const af::CheckpointPlan blocks(f, 1);
        auto w = model.createWorkspace();
        auto h = blocks.createHvpWorkspace();
        Data point(2), g(2), p(2);
        model.evaluate(w, point, test.direction, g, p);
        check(g == point && p == test.expected, "Weighted custom curvature");
        blocks.evaluateHvp(h, point, test.direction, g, p);
        check(g == point && p == test.expected, "Checkpointed weighted curvature");
    }

    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const double u = std::ldexp(1.0, -52);
    const Binary linear(
        [u](double a, double b) { return (1+u)*b-a; },
        [u](double, double) { return Binary::Gradient{-1,1+u}; });
    const auto f = r.finalize(linear(x,y));
    auto w = f.createWorkspace();
    Data t(1), value(1);
    w.setInputs({0,0});
    f.forward(w);
    f.jvp(w, {1,1-u}, t);
    check(t[0] == -u*u, "Rounded away custom tangent");
    const af::ValuePlan compact(f);
    auto dual = compact.createJvpWorkspace();
    compact.evaluateJvp(dual, {0,0}, {1,1-u}, value, t);
    check(t[0] == -u*u, "Rounded away compact custom tangent");
}

void extremes() {
    af::Recorder r;
    const auto x = r.input();
    const Binary cancel([](double a, double b) { return 1e308*(a-b); },
        [](double, double) { return Binary::Gradient{1e308,-1e308}; },
        [](double, double) { return Binary::Hessian{0,0,0}; });
    const auto f = r.finalize(cancel(x,x)*3.0 + x);
    auto w = f.createWorkspace();
    w.setInputs({1});
    f.forward(w);
    f.reverse(w);
    Data t(1);
    f.jvp(w, {3}, t);
    check(w.value() == 1 && t[0] == 3, "Scaled and cancelling tangents");
    f.reverse(w);
    check(w.gradient(0) == 1, "Repeated argument erased an existing adjoint");

    const Binary large([](double a, double b) { return 5e307*(a*a+b*b); },
        [](double a, double b) { return Binary::Gradient{1e308*a,1e308*b}; },
        [](double, double) { return Binary::Hessian{1e308,0,1e308}; });
    const af::SecondOrder second(r.finalize(large(x,x)*0.25));
    auto h = second.createWorkspace();
    Data g(1);
    second.evaluate(h, {0}, {1}, g, t);
    check(t[0] == 5e307, "Scaled repeated argument curvature");
}
} // namespace

int main() {
    replay(model());
    replay(af::optimize(model()));
    ownership();
    passive();
    contracts();
    repeated();
    weighted();
    extremes();
}
