#pragma once

#include <cmath>
#include <stdexcept>
#include <utility>

namespace adjointforge::detail {

enum class Binary : unsigned char { power, angle, hypotenuse, minimum, maximum };

inline double binaryValue(Binary op, double a, double b, bool exponentActive) {
    switch (op) {
    case Binary::power:
        if (exponentActive && a <= 0.0)
            throw std::domain_error("pow requires a positive base for an active exponent");
        if (a < 0.0 && b != std::trunc(b))
            throw std::domain_error("pow requires an integer exponent for a negative base");
        if (a == 0.0 && b < 0.0)
            throw std::domain_error("pow of zero with a negative exponent");
        return b == 0.0 ? 1.0 : std::pow(a, b);
    case Binary::angle:
        if (a == 0.0 && b == 0.0)
            throw std::domain_error("atan2 is undefined at the origin");
        return std::atan2(a, b);
    case Binary::hypotenuse: return std::hypot(a, b);
    case Binary::minimum: return a <= b ? a : b;
    case Binary::maximum: return a >= b ? a : b;
    }
    throw std::logic_error("Unknown binary operation");
}

inline std::pair<double, double> binaryPullback(Binary op, double a, double b,
                                               double value, double seed, bool exponentActive) {
    switch (op) {
    case Binary::power: {
        // Forward has validated the domain. At zero only passive, nonnegative
        // exponents remain. The constant function x^0 has derivative zero.
        if (a == 0.0) {
            if (b > 0.0 && b < 1.0)
                throw std::domain_error("pow derivative is singular at zero");
            return {b == 1.0 ? seed : 0.0, 0.0};
        }

        // Keep seed * value in mantissa/exponent form until the final scale.
        // An underflowed power can still have a representable derivative.
        int ev, es, ea, eb;
        double m = std::frexp(value, &ev);
        if (!std::isnormal(value)) {
            const double eighth = std::pow(std::abs(a), b * 0.125);
            m = std::frexp(eighth, &ev);
            m *= m;
            m *= m;
            m *= m;
            ev *= 8;
            if (a < 0.0 && std::fmod(b, 2.0) != 0.0) m = -m;
        }
        const double scaled = std::frexp(seed, &es) * m;
        const double ma = std::frexp(a, &ea);
        const double mb = std::frexp(b, &eb);
        const double da = std::scalbn(scaled * mb / ma, es + ev + eb - ea);
        const double db = exponentActive ? std::scalbn(scaled * std::log(a), es + ev) : 0.0;
        return {da, db};
    }
    case Binary::angle:
    case Binary::hypotenuse: {
        if (a == 0.0 && b == 0.0) {
            if (op == Binary::angle) throw std::domain_error("atan2 is undefined at the origin");
            return {0.0, 0.0};
        }

        // Scale the norm before squaring. Keep the original components for
        // the numerators so a large seed can recover a tiny component.
        int e, es, ea, eb;
        std::frexp(std::fmax(std::abs(a), std::abs(b)), &e);
        const double x = std::scalbn(a, -e), y = std::scalbn(b, -e);
        const double norm2 = x * x + y * y;
        const double s = std::frexp(seed, &es);
        const double ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
        if (op == Binary::angle) {
            return {std::scalbn(s * mb / norm2, es + eb - 2 * e),
                    std::scalbn(-s * ma / norm2, es + ea - 2 * e)};
        }
        const double factor = s / std::sqrt(norm2);
        return {std::scalbn(factor * ma, es + ea - e), std::scalbn(factor * mb, es + eb - e)};
    }
    case Binary::minimum:
    case Binary::maximum:
        if (op == Binary::minimum ? a <= b : a >= b) return {seed, 0.0};
        return {0.0, seed};
    }
    throw std::logic_error("Unknown binary operation");
}

} // namespace adjointforge::detail
