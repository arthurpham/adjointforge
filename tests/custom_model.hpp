#pragma once

#include <adjointforge/custom.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace custom_test {
namespace af = adjointforge;
using Data = std::vector<double>;
using Index = std::size_t;
using Binary = af::CustomBinary;

inline void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a custom function error");
}

inline af::CustomUnary curve(double bias = 1.0) {
    return {[bias](double x) { return x*(0.5*x + bias); },
            [bias](double x) { return x+bias; },
            [](double) { return 1.0; }};
}

inline Binary quadratic() {
    return {[](double x, double y) { return x*x + 3*x*y + 4*y*y; },
            [](double x, double y) { return Binary::Gradient{2*x+3*y, 3*x+8*y}; },
            [](double, double) { return Binary::Hessian{2, 3, 8}; }};
}

struct RepeatedCase {
    Binary::Hessian partials;
    double seed, direction, expected;
};

inline std::vector<RepeatedCase> repeatedCases() {
    const auto large = std::ldexp(1.0, 1000);
    const auto tiny = (std::numeric_limits<double>::denorm_min)();
    const auto limit = (std::numeric_limits<double>::max)();
    return {
        {{large, -0.5*large, 1}, 1, 1, 1},
        {{1, -0.5*large, large}, 2, -3, -6},
        {{-large, 0.5*large, -1}, -2, -4, -8},
        {{large, -0.5*large, tiny}, large, std::ldexp(1.0, 74), 1},
        {{limit, -limit, limit}, 1, 1, 0},
        {{limit, limit, limit}, 0.25, 1, limit},
        {{-0.5*limit, limit, -limit}, 0.25, 2, 0.25*limit},
        {{large, tiny, -large}, large, std::ldexp(1.0, 73), 1}
    };
}

inline Binary quadraticForm(Binary::Hessian h) {
    return Binary(
        [h](double x, double y) {
            return 0.5*((h.dxx*x+h.dxy*y)*x + (h.dxy*x+h.dyy*y)*y);
        },
        [h](double x, double y) {
            return Binary::Gradient{h.dxx*x+h.dxy*y, h.dxy*x+h.dyy*y};
        },
        [h](double, double) { return h; });
}

inline af::Function repeatedModel(const RepeatedCase& test) {
    // At the origin the value and both partials are zero. Along (x,x)
    // the curvature is the sum of all four Hessian entries.
    af::Recorder r;
    auto x = r.input();
    return r.finalize(test.seed*quadraticForm(test.partials)(x,x));
}

struct WeightedCase {
    Binary::Hessian partials;
    double seed;
    Data direction, expected;
};

inline std::vector<WeightedCase> weightedCases() {
    // (1+u)*(1-u) rounds to 1, but its residual survives subtraction.
    const double u = std::ldexp(1.0, -52);
    const double lo = std::ldexp(1.0, -250), hi = std::ldexp(1.0, 250);
    const double a = std::ldexp(1.0, 800), b = std::ldexp(1.0, 500);
    const double large = std::ldexp(1.0, 900), tiny = std::ldexp(1.0, -900);
    return {
        {{-1, 1+u, 0}, 1, {1,1-u}, {-u*u,1+u}},
        {{0, 1+u, -1}, -2, {1-u,1}, {-2*(1+u),2*u*u}},
        {{lo, lo, -lo}, lo, {2*lo,lo}, {3*lo*lo*lo,lo*lo*lo}},
        {{hi, hi, -hi}, hi, {hi,-hi}, {0,2*hi*hi*hi}},
        {{a, a, 0}, std::ldexp(1.0, -400), {b,-b}, {0,large}},
        {{1/a, 1/a, 0}, std::ldexp(1.0, 400), {1/b,-1/b}, {0,tiny}},
        {{a, 0, -a}, std::ldexp(1.0, -400), {b,b}, {large,-large}},
        {{0, 1/a, 0}, std::ldexp(1.0, 400), {-1/b,0}, {0,-tiny}}
    };
}

inline af::Function weightedModel(const WeightedCase& test) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    return r.finalize(test.seed*quadraticForm(test.partials)(x,y));
}

inline af::Function model() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto b = quadratic();
    const auto z = b(x,y);
    return r.finalize({curve()(z)+x*y, z, b(x,2.0), b(2.0,y), b(x,x)});
}

struct Reference {
    Data values, gradient, tangents, product, matrix;
    Reference(double x, double y, double dx, double dy) {
        const double z = x*x+3*x*y+4*y*y, a = 2*x+3*y, b = 3*x+8*y;
        values = {0.5*z*z + z + x*y, z, x*x + 6*x + 16, 4 + 6*y + 4*y*y, 8*x*x};
        gradient = {(1+z)*a + y, (1+z)*b + x};
        tangents = {gradient[0]*dx + gradient[1]*dy, a*dx+b*dy,
                    (2*x+6)*dx, (6+8*y)*dy, 16*x*dx};
        const double xx = a*a + 2*(1+z), xy = a*b + 3*(1+z) + 1, yy = b*b + 8*(1+z);
        product = {xx*dx + xy*dy, xy*dx + yy*dy};
        matrix = {xx, xy, xy, yy};
    }
};
} // namespace custom_test
