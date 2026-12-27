#pragma once

#include <cmath>

namespace adjointforge::detail {

// Compute seed * numerator / denominator^2. The recorded quotient is a
// convenient shortcut except when it or the scaled product loses range.
inline double denominatorContribution(double seed, double numerator,
                                      double denominator, double quotient) {
    if (!std::isfinite(seed) || !std::isfinite(numerator) ||
        !std::isfinite(denominator) || denominator == 0.0)
        return seed * quotient / denominator;
    if (numerator == 0.0 || seed == 0.0) return 0.0;
    const double product = seed * quotient;
    if (std::isnormal(quotient) && std::isnormal(product))
        return product / denominator;

    // Keep mantissas in a safe range. This works even on Windows, where
    // long double has the same exponent range as double.
    int es, en, ed;
    const double s = std::frexp(seed, &es);
    const double n = std::frexp(numerator, &en);
    const double d = std::frexp(denominator, &ed);
    return std::scalbn((s * n) / (d * d), es + en - 2 * ed);
}

} // namespace adjointforge::detail
