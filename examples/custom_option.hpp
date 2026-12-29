#pragma once

#include <adjointforge/custom.hpp>
#include <cmath>
#include <stdexcept>

namespace custom_option {

// Undiscounted Black call. The recorded arguments are the forward and
// total standard deviation (volatility times the square root of time).
inline adjointforge::CustomBinary call(double strike) {
    using Call = adjointforge::CustomBinary;
    if (!(strike > 0) || !std::isfinite(strike))
        throw std::domain_error("Expected a finite positive strike");
    const auto d1 = [strike](double forward, double deviation) {
        if (!(forward > 0 && deviation > 0))
            throw std::domain_error("Expected a positive forward and standard deviation");
        return std::log(forward/strike)/deviation + 0.5*deviation;
    };
    return Call{
        [=](double f, double s) {
            const double a = d1(f,s);
            return f*adjointforge::normal_cdf(a) - strike*adjointforge::normal_cdf(a-s);
        },
        [=](double f, double s) {
            const double a = d1(f,s);
            return Call::Gradient{adjointforge::normal_cdf(a), f*adjointforge::normal_pdf(a)};
        },
        [=](double f, double s) {
            const double a = d1(f,s), b = a-s, density = adjointforge::normal_pdf(a);
            return Call::Hessian{density/(f*s), -density*b/s, f*density*a*b/s};
        }};
}

} // namespace custom_option
