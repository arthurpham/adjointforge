#include "../examples/option_model.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using Market = option::Market<double>;

void check(const char* label, double actual, double expected) {
    if (!(std::abs(actual - expected) <= 1e-10 * (1.0 + std::abs(expected)))) {
        std::cerr << label << " expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("Black-Scholes mismatch");
    }
}

double cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

void scenario(const adjointforge::Function& f, adjointforge::Workspace& w, Market m) {
    option::set_market(w, m);
    f.forward(w);
    const auto reference = option::black_scholes(m);
    check("call", w.value(0), reference.call);
    check("put", w.value(1), reference.put);

    // Independent closed-form derivatives with respect to the five inputs.
    const double root = std::sqrt(m.years);
    const double discount = std::exp(-m.rate * m.years);
    const double pv = m.strike * discount;
    const double d1 = (std::log(m.spot / m.strike) +
                       (m.rate + 0.5 * m.volatility * m.volatility) * m.years)
                      / (m.volatility * root);
    const double d2 = d1 - m.volatility * root;
    const double pdf = std::exp(-0.5 * d1 * d1) / std::sqrt(2.0 * std::acos(-1.0));
    for (std::size_t i = 0; i < 2; ++i) {
        const double sign = i == 0 ? 1.0 : -1.0;
        const double exercise = sign * cdf(sign * d2);
        f.reverse(w, i);
        check("delta", w.gradient(0), sign * cdf(sign * d1));
        check("strike", w.gradient(1), -discount * exercise);
        check("vega", w.gradient(2), m.spot * pdf * root);
        check("rho", w.gradient(3), pv * m.years * exercise);
        check("maturity", w.gradient(4),
              m.spot * pdf * m.volatility / (2 * root) + m.rate * pv * exercise);
    }

    // Call minus put replicates a long forward with the same strike.
    check("parity", w.value(0) - w.value(1), m.spot - pv);
    f.reverse(w, {1.0, -1.0});
    const std::array<double, 5> parity{1.0, -discount, 0.0, m.years * pv, m.rate * pv};
    for (std::size_t i = 0; i < parity.size(); ++i)
        check("parity gradient", w.gradient(i), parity[i]);
}
} // namespace

int main() {
    const auto f = option::record();
    auto w = f.createWorkspace();
    for (auto bad : {Market{0, 100, 0.2, 0, 1}, Market{100, -1, 0.2, 0, 1},
                     Market{100, 100, -0.1, 0, 1}, Market{100, 100, 0.2, 0, 0}}) {
        try { option::set_market(w, bad); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("Accepted invalid market");
    }

    scenario(f, w, {100, 100, 0.20, 0.05, 1});
    check("benchmark call", w.value(0), 10.450583572185565);
    check("benchmark put", w.value(1), 5.573526022256971);
    scenario(f, w, {80, 110, 0.45, -0.02, 3.5});
    scenario(f, w, {125, 100, 0.20, 0.0, 0.5});
    scenario(f, w, {100, 100, 0.15, 0.01, 1.0 / 365.0});
    scenario(f, w, {50, 100, 0.12, 0.03, 0.25});
}
