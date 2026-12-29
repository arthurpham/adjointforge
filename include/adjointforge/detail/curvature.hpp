#pragma once

#include "graph.hpp"
#include "scaled.hpp"

namespace adjointforge::detail {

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

// The restricted function f(x,x) has curvature fxx + 2*fxy + fyy.
// Recover the rounding error in both additions before weighting. Otherwise
// cancellation of the two largest terms can erase the entire derivative.
inline double repeatedCurvature(const CustomRule::Hessian& h, double seed, double dx) {
    if (!h.dxy && !h.dyy) return CurvatureScale{}.weight({seed, dx, h.dxx});
    const auto sum = [](double a, double b, double c) {
        const auto residual = [](double x, double y, double s) {
            // FastTwoSum with the larger magnitude first.
            return std::abs(x) >= std::abs(y) ? y - (s-x) : x - (s-y);
        };
        const double ab = a + b;
        if (!std::isfinite(ab)) return ab;
        const double total = ab + c;
        if (!std::isfinite(total)) return total;
        return total + (residual(a, b, ab) + residual(ab, c, total));
    };
    const double value = sum(h.dxx, h.dyy, 2*h.dxy);
    if (std::isfinite(value)) return CurvatureScale{}.weight({seed, dx, value});
    // Four finite terms fit after scaling by a quarter. Restore the
    // exponent together with the seed and direction to avoid overflow.
    return CurvatureScale{}.weight({seed, dx, 4.0, sum(0.25*h.dxx, 0.25*h.dyy, 0.5*h.dxy)});
}

// Directional derivative of the local pullback with the incoming seed
// held fixed. Linear operations and selected branches have no such term.
template<class Values, class Add>
inline void addCurvature(const std::vector<Node>& nodes, Index i,
                         const Values& v, const Values& d,
                         double seed, Add add) {
    const auto& n = nodes[i];
    const Index a = n.a, b = n.b;
    if (n.op == Op::custom) {
        const auto h = n.rule->hessian(v[a], v[b]);
        checked(h.dxx);
        checked(h.dxy);
        checked(h.dyy);
        if (a == b) {
            add(a, repeatedCurvature(h, seed, d[a]));
        } else {
            add(a, CurvatureScale{}.determinant(h.dxx, d[a], -h.dxy, d[b]).weight({seed}));
            add(b, CurvatureScale{}.determinant(h.dxy, d[a], -h.dyy, d[b]).weight({seed}));
        }
        return;
    }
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
