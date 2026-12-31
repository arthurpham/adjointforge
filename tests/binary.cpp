#include <iostream>
#include <adjointforge/adjointforge.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace af = adjointforge;

namespace {
void near(double actual, double expected, const char* message, double rel = 2e-13) {
    if (!(std::abs(actual - expected) <= rel * std::abs(expected)))
    {
        std::cerr << message << " expected " << expected << " actual " << actual << '\n';
        throw std::runtime_error(message);
    }
}

void binary() {
    using std::atan2;
    using std::hypot;
    using std::max;
    using std::min;
    using std::pow;
    af::Tape t;
    auto x = t.input();
    auto y = t.input();
    auto check = [&](auto op, const char* name) {
        constexpr double h = 1e-5;
        const auto r = t.evaluate(op(x, y), {2.0, 3.0});
        near(r.value, op(2.0, 3.0), name);
        near(r.gradient[0], (op(2.0 + h, 3.0) - op(2.0 - h, 3.0)) / (2 * h), name, 1e-8);
        near(r.gradient[1], (op(2.0, 3.0 + h) - op(2.0, 3.0 - h)) / (2 * h), name, 1e-8);
        const auto left = t.evaluate(op(x, 3.0), {2.0, 3.0});
        const auto right = t.evaluate(op(2.0, y), {2.0, 3.0});
        near(left.value, r.value, name);
        near(right.value, r.value, name);
        near(left.gradient[0], r.gradient[0], name);
        near(right.gradient[1], r.gradient[1], name);
        near(left.gradient[1], 0.0, name);
        near(right.gradient[0], 0.0, name);
    };
    check([](auto a, auto b) { return pow(a, b); }, "pow");
    check([](auto a, auto b) { return atan2(a, b); }, "atan2");
    check([](auto a, auto b) { return hypot(a, b); }, "hypot");
    check([](auto a, auto b) { return min(a, b); }, "min");
    check([](auto a, auto b) { return max(a, b); }, "max");
}

void boundaries() {
    af::Tape t;
    auto x = t.input();
    auto y = t.input();
    for (auto op : {af::min(x, y), af::max(x, y)}) {
        const auto tie = t.evaluate(op, {5.0, 5.0});
        near(tie.gradient[0], 1.0, "left tie");
        near(tie.gradient[1], 0.0, "right tie");
    }
    for (double scale : {1e-200, 1e200}) {
        const auto angle = t.evaluate(af::atan2(x, y), {3 * scale, 4 * scale});
        near(angle.gradient[0], 4.0 / (25 * scale), "scaled atan2 first");
        near(angle.gradient[1], -3.0 / (25 * scale), "scaled atan2 second");
        const auto norm = t.evaluate(af::hypot(x, y), {3 * scale, 4 * scale});
        near(norm.value, 5 * scale, "scaled hypot");
        near(norm.gradient[0], 0.6, "scaled hypot first");
        near(norm.gradient[1], 0.8, "scaled hypot second");
    }
    const auto origin = t.evaluate(af::hypot(x, y), {0.0, 0.0});
    near(origin.gradient[0], 0.0, "hypot origin first");
    near(origin.gradient[1], 0.0, "hypot origin second");

    const auto cube = t.evaluate(af::pow(x, 3.0), {-2.0, 0.0});
    near(cube.value, -8.0, "negative base");
    near(cube.gradient[0], 12.0, "negative base derivative");
    for (double exponent : {0.0, 1.0, 1.5, 2.0}) {
        const auto r = t.evaluate(af::pow(x, exponent), {0.0, 0.0});
        near(r.value, exponent == 0 ? 1.0 : 0.0, "zero base");
        near(r.gradient[0], exponent == 1 ? 1.0 : 0.0, "zero base derivative");
    }
    auto rejects = [&](af::Scalar op, double base, double exponent) {
        try { t.evaluate(op, {base, exponent}); }
        catch (const std::domain_error&) { return; }
        throw std::runtime_error("Expected std::domain_error");
    };
    rejects(af::atan2(x, y), 0.0, 0.0);
    rejects(af::pow(x, y), -2.0, 3.0);
    rejects(af::pow(x, y), 0.0, 2.0);
    rejects(af::pow(x, 0.5), -1.0, 0.0);
    rejects(af::pow(x, 0.5), 0.0, 0.0);
    rejects(af::pow(x, -1.0), 0.0, 0.0);
}

void fused() {
    using std::fma;
    af::Tape t;
    auto x = t.input();
    auto y = t.input();
    auto z = t.input();
    auto check = [&](af::Scalar op, double dx, double dy, double dz) {
        const auto r = t.evaluate(op, {2.0, 3.0, 5.0});
        near(r.value, 11.0, "fma value");
        near(r.gradient[0], dx, "fma first");
        near(r.gradient[1], dy, "fma second");
        near(r.gradient[2], dz, "fma third");
    };
    check(fma(x, y, z), 3, 2, 1);
    check(fma(x, y, 5.0), 3, 2, 0);
    check(fma(x, 3.0, z), 3, 0, 1);
    check(fma(2.0, y, z), 0, 2, 1);
    check(fma(x, 3.0, 5.0), 3, 0, 0);
    check(fma(2.0, y, 5.0), 0, 2, 0);
    check(fma(2.0, 3.0, z), 0, 0, 1);
    const auto shared = t.evaluate(af::fma(x, x, x), {3.0, 0.0, 0.0});
    near(shared.gradient[0], 7.0, "repeated fma argument");
    for (auto cancellation : {fma(x, -1.0, x), fma(-1.0, x, x), fma(x, x, x)}) {
        auto expr = x + 1e20 * cancellation;
        near(t.evaluate(expr, {-0.5, 0.0, 0.0}).gradient[0], 1.0, "FMA cancellation");
    }
    constexpr double a = 1.0 + 0x1p-27, b = 1.0 - 0x1p-27;
    const auto op = fma(x, y, z);
    auto exact = [&](double u, double v, double w, double expected) {
        near(t.evaluate(op, {u, v, w}).value, expected, "fused rounding", 0.0);
    };
    exact(a, b, -1.0, -0x1p-54);
    // The exact products lie halfway between doubles. A tiny addend
    // changes the rounding, even if a wider intermediate loses it.
    for (double sign : {1.0, -1.0}) {
        exact(sign*a, 1.0 + 0x1p-26, 0.0, sign*0x1.0000006000000p0);
        exact(sign*a, 1.0 + 0x1p-26, sign*0x1p-200, sign*0x1.0000006000001p0);
        exact(sign*(a + 0x1p-26), 1.0 + 0x1p-26, -sign*0x1p-200, sign*0x1.000000a000001p0);
    }
}
} // namespace

int main() {
    binary();
    boundaries();
    fused();
}
