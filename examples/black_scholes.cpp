#include "option_model.hpp"
#include <iostream>

int main() {
    const option::Market<double> market{100.0, 100.0, 0.20, 0.05, 1.0};
    const auto reference = option::black_scholes(market);
    std::cout << "Double prices  " << reference.call << "  " << reference.put << '\n';

    const auto f = option::record();
    auto w = f.createWorkspace();
    option::set_market(w, market);
    f.forward(w);

    // Sensitivities are per unit change. Calendar theta is minus dPrice/dYears.
    for (std::size_t i = 0; i < f.outputCount(); ++i) {
        f.reverse(w, i);
        std::cout << (i == 0 ? "Call" : "Put") << "  price " << w.value(i)
                  << "  delta " << w.gradient(0) << "  vega " << w.gradient(2)
                  << "  rho " << w.gradient(3) << "  theta " << -w.gradient(4) << '\n';
    }
}
