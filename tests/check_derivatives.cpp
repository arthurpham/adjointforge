#include "../examples/check_derivatives.hpp"
#include "custom_model.hpp"
#include <limits>

namespace {
using namespace custom_test;
using derivative_check::inspect;
using derivative_check::Result;

void incorrectPartials() {
    // The value is correct. The supplied dx and both mixed terms are wrong.
    const Binary wrong(
        [](double x, double y) { return x*x + 3*x*y + 4*y*y; },
        [](double x, double y) { return Binary::Gradient{2*x+3*y+1, 3*x+8*y}; },
        [](double, double) { return Binary::Hessian{2, -3, 8}; });
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto f = r.finalize(wrong(x,y));
    const auto report = inspect(f, {2,-1}, {0.25,0.125});
    check(report.gradient.size() == 2 && report.hessian.size() == 4, "Expected two variables");
    const auto verdict = [](const auto& estimate) { return estimate.assess(1e-10,1e-10); };
    check(verdict(report.gradient[0]) == Result::mismatch && verdict(report.gradient[1]) == Result::agree,
          "Incorrect first derivative not isolated");
    check(verdict(report.hessian[0]) == Result::agree && verdict(report.hessian[1]) == Result::mismatch &&
          verdict(report.hessian[2]) == Result::mismatch && verdict(report.hessian[3]) == Result::agree,
          "Incorrect mixed derivative not isolated");
    check(report.hessian[1].fine == 3 && report.hessian[2].fine == 3, "Value-only mixed partial");
}

void firstOnly() {
    const af::CustomUnary cube(
        [](double x) { return x*x*x; },
        [](double x) { return 3*x*x; });
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize(cube(x));
    const auto rough = inspect(f, {2}, {0.25}, false);
    check(rough.hessian.empty() && rough.gradient[0].assess(1e-6,1e-6) == Result::unresolved,
          "Two estimates disagree");
    const auto fine = inspect(f, {2}, {0.0001}, false);
    check(fine.gradient[0].assess(1e-6,1e-6) == Result::agree, "First-order check");
    rejects<std::logic_error>([&] { (void)inspect(f, {2}, {0.25}); });

    // A real slope of one is lost to rounding at this scale. Matching
    // zero estimates must not certify the deliberately wrong derivative.
    const af::CustomUnary offset(
        [](double v) { return 1e20+v; },
        [](double) { return 0.; });
    const auto noise = inspect(r.finalize(offset(x)), {1}, {0.25}, false);
    check(noise.gradient[0].assess(1e-7,1e-7) == Result::unresolved, "Cancellation floor");
}

void inputs() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize(curve()(x));
    const auto good = inspect(f, {0.5}, {0.125});
    check(good.gradient[0].assess(1e-10,0) == Result::agree &&
          good.hessian[0].assess(1e-10,0) == Result::agree, "Unary derivatives");
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double bad : {-1.0, inf, nan}) {
        rejects<std::invalid_argument>([&] { (void)good.gradient[0].assess(bad,0); });
        rejects<std::invalid_argument>([&] { (void)good.gradient[0].assess(0,bad); });
        rejects<std::invalid_argument>([&] { (void)inspect(f, {1}, {bad}); });
    }
    rejects<std::invalid_argument>([&] { (void)inspect(f, {1}, {0}); });
    rejects<std::invalid_argument>([&] { (void)inspect(f, {1}, {}); });
    rejects<std::invalid_argument>([&] { (void)inspect(f, {}, {1}); });
    rejects<std::invalid_argument>([&] { (void)inspect(f, {1e16}, {1}); });
    rejects<std::invalid_argument>([&] { (void)inspect(f, {0}, {(std::numeric_limits<double>::max)()}); });
    rejects<std::invalid_argument>([&] { (void)inspect(r.finalize({x,x}), {1}, {0.1}); });
    const auto bounded = r.finalize(af::log(x));
    rejects<std::domain_error>([&] { (void)inspect(bounded, {0.25}, {0.5}); });
}
} // namespace

int main() {
    incorrectPartials();
    firstOnly();
    inputs();
}
