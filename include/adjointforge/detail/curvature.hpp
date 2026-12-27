#pragma once

#include "graph.hpp"
#include <algorithm>
#include <initializer_list>

namespace adjointforge::detail {

// Keep a short product in range even when a local second derivative
// underflows or overflows before it is weighted by the two sweeps.
class CurvatureScale {
    double mantissa_ = 1.0;
    int exponent_ = 0;

public:
    CurvatureScale& multiply(double x) {
        int e;
        mantissa_ *= std::frexp(x, &e);
        exponent_ += e;
        return *this;
    }
    // Factor 2^shift*a*b - c*d before applying a potentially very large weight.
    // Normalize the products by a common power of two and compensate
    // rounding of the second product when the two nearly cancel.
    CurvatureScale& determinant(double a, double b, double c, double d, int shift = 0) {
        if (!a || !b) return multiply(-c).multiply(d);
        if (!c || !d) {
            exponent_ += shift;
            return multiply(a).multiply(b);
        }
        int ea, eb, ec, ed;
        const double ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
        const double mc = std::frexp(c, &ec), md = std::frexp(d, &ed);
        ea += shift;
        const int e = (std::max)(ea + eb, ec + ed);
        const double left = std::scalbn(ma, ea + eb - e);
        const double right = std::scalbn(mc, ec + ed - e);
        const double rounded = right * md;
        exponent_ += e;
        return multiply(std::fma(left, mb, -rounded) + std::fma(-right, md, rounded));
    }
    CurvatureScale& exponential(double x) {
        if (x > expScaleThreshold) return multiply(std::exp(x));
        const double part = std::exp(0.25 * x);
        return multiply(part).multiply(part).multiply(part).multiply(part);
    }
    double weight(std::initializer_list<double> factors,
                  std::initializer_list<double> divisors = {}) const {
        auto result = *this;
        for (const double x : factors) result.multiply(x);
        for (const double x : divisors) {
            int e;
            result.mantissa_ /= std::frexp(x, &e);
            result.exponent_ -= e;
        }
        return std::scalbn(result.mantissa_, result.exponent_);
    }
};

// seed * f''(x) * dx for a scalar primitive.
inline double unaryCurvature(Unary op, double x, double y, double seed, double dx) {
    if (!dx) return 0.0;
    CurvatureScale s;
    switch (op) {
    case Unary::neg:
    case Unary::abs: return 0.0;
    case Unary::exp:
        if (x > expScaleThreshold) return s.weight({seed, dx, y});
        [[fallthrough]];
    case Unary::expm1: return s.exponential(x).weight({seed, dx});
    case Unary::log: return s.weight({-seed, dx}, {x, x});
    case Unary::log1p: return s.weight({-seed, dx}, {1 + x, 1 + x});
    case Unary::sqrt: return s.weight({-0.25, seed, dx}, {y, y, y});
    case Unary::sin:
    case Unary::cos: return s.weight({-seed, dx, y});
    case Unary::tan: return s.weight({2, seed, dx, y, 1 + y * y});
    case Unary::atan: {
        if (std::abs(x) > 1.0) {
            const double h = x + 1.0 / x;
            return s.weight({-2, seed, dx}, {x, h, h});
        }
        const double h = 1 + x * x;
        return s.weight({-2, seed, dx, x}, {h, h});
    }
    case Unary::sinh:
    case Unary::cosh: return s.weight({seed, dx, y});
    case Unary::tanh: {
        // Split the tail so two large weights can still recover it.
        const double e = std::exp(-std::abs(x));
        const double h = 1 + e * e;
        if (std::abs(x) > 1100.0) return 0.0;
        return s.exponential(-2 * std::abs(x)).weight({-8, y, seed, dx}, {h, h});
    }
    case Unary::erf:
    case Unary::erfc:
        if (std::abs(x) > 50) return 0.0;
        return s.exponential(-x*x).weight({op == Unary::erf ? -2.0 : 2.0,
                                            x, twoOverSqrtPi, seed, dx});
    case Unary::normal_pdf:
    case Unary::normal_cdf:
        if (std::abs(x) > 70) return 0.0;
        return s.exponential(-0.5*x*x).weight({op == Unary::normal_pdf ? (x-1)*(x+1) : -x,
                                                invSqrtTwoPi, seed, dx});
    }
    throw std::logic_error("Unknown unary operation");
}

inline std::pair<double, double> powerCurvature(double x, double y, double z, double seed,
                                                 double dx, double dy, bool activeExponent) {
    if (x == 0.0) {
        if (y > 1.0 && y < 2.0) throw std::domain_error("Singular power curvature at zero");
        return {y == 2.0 ? CurvatureScale{}.weight({2, seed, dx}) : 0.0, 0.0};
    }
    CurvatureScale s;
    s.multiply(seed);
    if (std::isnormal(z)) s.multiply(z);
    else {
        const double part = std::pow(std::abs(x), y * 0.125);
        for (int k = 0; k < 8; ++k) s.multiply(part);
        if (x < 0 && std::fmod(y, 2.0) != 0.0) s.multiply(-1.0);
    }
    const double xx = s.weight({y, y-1, dx}, {x, x});
    if (!activeExponent) return {xx, 0.0};
    const double logx = std::log(x);
    const double mixed = 1 + y * logx;
    if (!std::isfinite(mixed)) return {xx, 0.0}; // power is far below binary64 range
    return {xx + s.weight({dy, mixed}, {x}),
            s.weight({dx, mixed}, {x}) + s.weight({dy, logx, logx})};
}

// Directional derivative of the local pullback with the incoming seed
// held fixed. Linear operations and selected branches have no such term.
template<class Add>
inline void addCurvature(const std::vector<Node>& nodes, Index i,
                         const std::vector<double>& v, const std::vector<double>& d,
                         double seed, Add add) {
    const auto& n = nodes[i];
    const Index a = n.a, b = n.b;
    if (n.op == Op::unary) {
        add(a, unaryCurvature(n.unary, v[a], v[i], seed, d[a]));
        return;
    }
    if (n.op == Op::mul || n.op == Op::fused) {
        add(a, seed * d[b]);
        add(b, seed * d[a]);
        return;
    }
    if (n.op != Op::binary && n.op != Op::div) return;
    const double x = v[a], y = v[b], dx = d[a], dy = d[b];
    CurvatureScale s;
    s.multiply(seed);
    if (n.op == Op::div) {
        if (a == b) return;
        add(a, s.weight({-dy}, {y, y}));
        add(b, s.determinant(x, dy, dx, y, 1).weight({}, {y, y, y}));
        return;
    }
    switch (n.binary) {
    case Binary::minimum:
    case Binary::maximum: break;
    case Binary::power: {
        const auto terms = powerCurvature(x, y, v[i], seed, dx, dy, nodes[b].active);
        add(a, terms.first);
        add(b, terms.second);
        break;
    }
    case Binary::angle: {
        if (a == b) break;
        const double m = std::fmax(std::abs(x), std::abs(y));
        const double u = x/m, t = y/m, h = u*u + t*t;
        const double cross = (u-t)*(u+t);
        add(a, s.weight({-2, x, y, dx}, {m, m, m, m, h, h})
               + s.weight({cross, dy}, {m, m, h, h}));
        add(b, s.weight({2, x, y, dy}, {m, m, m, m, h, h})
               + s.weight({cross, dx}, {m, m, h, h}));
        break;
    }
    case Binary::hypotenuse: {
        const double m = std::fmax(std::abs(x), std::abs(y));
        if (m == 0.0 || a == b) break;
        const double r = std::hypot(x/m, y/m);
        s.determinant(y, dx, x, dy);
        add(a, s.weight({y}, {r, r, r, m, m, m}));
        add(b, s.weight({-x}, {r, r, r, m, m, m}));
        break;
    }
    }
}

} // namespace adjointforge::detail
