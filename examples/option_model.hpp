#pragma once

#include <adjointforge/adjointforge.hpp>
#include <cmath>
#include <stdexcept>

namespace option {
template<class T>
struct Market {
    T spot, strike, volatility, rate, years;
};

template<class T>
struct Prices {
    T call, put;
};

// European exercise, no dividends. Rates and volatility are annual decimals.
template<class T>
Prices<T> black_scholes(const Market<T>& m) {
    using adjointforge::normal_cdf;
    using std::exp;
    using std::log;
    using std::sqrt;
    const auto width = m.volatility * sqrt(m.years);
    const auto d1 = (log(m.spot / m.strike) + m.rate * m.years) / width + 0.5 * width;
    const auto d2 = d1 - width;
    const auto discounted = m.strike * exp(-m.rate * m.years);
    return {m.spot * normal_cdf(d1) - discounted * normal_cdf(d2),
            discounted * normal_cdf(-d2) - m.spot * normal_cdf(-d1)};
}

inline adjointforge::Function record() {
    adjointforge::Recorder r;
    const Market<adjointforge::Scalar> inputs{r.input(), r.input(), r.input(), r.input(), r.input()};
    const auto prices = black_scholes(inputs);
    return r.finalize({prices.call, prices.put});
}

// Enforce financial preconditions on each scenario before evaluating the graph.
inline void set_market(adjointforge::Workspace& w, const Market<double>& m) {
    if (!(m.spot > 0 && m.strike > 0 && m.volatility > 0 && m.years > 0))
        throw std::invalid_argument("Positive spot, strike, volatility and years required");
    w.setInputs({m.spot, m.strike, m.volatility, m.rate, m.years});
}
} // namespace option
