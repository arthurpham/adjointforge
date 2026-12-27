#pragma once

#include <cmath>
#include <stdexcept>

namespace adjointforge::detail {

enum class Unary : unsigned char {
    neg, exp, log, sqrt, expm1, log1p, sin, cos, tan, atan, sinh, cosh,
    tanh, abs, erf, erfc, normal_pdf, normal_cdf
};

inline constexpr double invSqrtTwoPi = 0.39894228040143267794;
inline constexpr double invSqrtTwo = 0.70710678118654752440;
inline constexpr double twoOverSqrtPi = 1.12837916709551257390;

inline double unaryValue(Unary op, double x) {
    switch (op) {
    case Unary::neg: return -x;
    case Unary::exp: return std::exp(x);
    case Unary::log:
        if (!(x > 0.0)) throw std::domain_error("log requires x > 0");
        return std::log(x);
    case Unary::sqrt:
        if (!(x >= 0.0)) throw std::domain_error("sqrt requires x >= 0");
        return std::sqrt(x);
    case Unary::expm1: return std::expm1(x);
    case Unary::log1p:
        if (!(x > -1.0)) throw std::domain_error("log1p requires x > -1");
        return std::log1p(x);
    case Unary::sin: return std::sin(x);
    case Unary::cos: return std::cos(x);
    case Unary::tan: return std::tan(x);
    case Unary::atan: return std::atan(x);
    case Unary::sinh: return std::sinh(x);
    case Unary::cosh: return std::cosh(x);
    case Unary::tanh: return std::tanh(x);
    case Unary::abs: return std::abs(x);
    case Unary::erf: return std::erf(x);
    case Unary::erfc: return std::erfc(x);
    case Unary::normal_pdf:
        if (std::abs(x) > 40.0) return 0.0;
        return invSqrtTwoPi * std::exp(-0.5 * x * x);
    case Unary::normal_cdf: return 0.5 * std::erfc(-x * invSqrtTwo);
    }
    throw std::logic_error("Unknown unary operation");
}

// For very small exponentials a large seed can recover a representable
// derivative. Split the exponential before the unscaled value underflows.
inline constexpr double expScaleThreshold = -700.0;

inline double scaledExp(double seed, double exponent) {
    if (exponent > expScaleThreshold) return seed * std::exp(exponent);
    const double factor = std::exp(0.25 * exponent);
    return seed * factor * factor * factor * factor;
}

inline double unaryPullback(Unary op, double x, double value, double seed) {
    switch (op) {
    case Unary::neg: return -seed;
    case Unary::exp: return x > expScaleThreshold ? seed * value : scaledExp(seed, x);
    case Unary::log: return seed / x;
    case Unary::sqrt:
        if (value == 0.0) {
            if (seed == 0.0) return 0.0;
            throw std::domain_error("sqrt derivative is singular at zero");
        }
        return seed / (2.0 * value);
    case Unary::expm1: return scaledExp(seed, x);
    case Unary::log1p: return seed / (1.0 + x);
    case Unary::sin: return seed * std::cos(x);
    case Unary::cos: return -seed * std::sin(x);
    case Unary::tan: return seed * (1.0 + value * value);
    case Unary::atan:
        if (std::abs(x) > 1.0) return (seed / x) / (x + 1.0 / x);
        return seed / (1.0 + x * x);
    case Unary::sinh: return seed * std::cosh(x);
    case Unary::cosh: return seed * std::sinh(x);
    case Unary::tanh: {
        // 1 - tanh(x)^2 loses the entire derivative in the tails.
        const double e = std::exp(-std::abs(x));
        const double sech = (2.0 * e) / (1.0 + e * e);
        return seed * sech * sech;
    }
    case Unary::abs: return x < 0.0 ? -seed : (x > 0.0 ? seed : 0.0);
    case Unary::erf:
    case Unary::erfc:
        if (std::abs(x) > 40.0) return 0.0;
        return (op == Unary::erf ? twoOverSqrtPi : -twoOverSqrtPi)
               * scaledExp(seed, -x * x);
    case Unary::normal_pdf:
        if (std::abs(x) < 1.0) return (-seed * x) * value;
        if (std::abs(x) < 37.0) return seed * (-x * value);
        // Beyond 55 standard deviations even the largest finite seed
        // yields a magnitude below half of the smallest subnormal double.
        if (std::abs(x) > 55.0) return 0.0;
        return (-x * invSqrtTwoPi) * scaledExp(seed, -0.5 * x * x);
    case Unary::normal_cdf:
        if (std::abs(x) > 55.0) return 0.0;
        return invSqrtTwoPi * scaledExp(seed, -0.5 * x * x);
    }
    throw std::logic_error("Unknown unary operation");
}

} // namespace adjointforge::detail
