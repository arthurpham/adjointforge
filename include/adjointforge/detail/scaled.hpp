#pragma once

#include "unary.hpp"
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

// A directional derivative can be finite even when the two products
// overflow before cancellation. Inputs and partials have been checked.
inline double customDot(double x, double dx, double y, double dy) {
    if (!y || !dy) return x * dx;
    if (!x || !dx) return y * dy;
    return CurvatureScale{}.determinant(x, dx, -y, dy).weight({});
}

} // namespace adjointforge::detail
