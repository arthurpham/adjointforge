#include "pricing.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

void check(double value, double expected) {
    if (!(std::abs(value - expected) <= 1e-12 * (1.0 + std::abs(expected))))
        throw std::runtime_error("Cash flow validation failed");
}

int main() {
    const auto bytes = pricing::recordPortfolio();
    const pricing::Portfolio model(bytes);
    auto session = model.makeSession();
    auto second = model.makeSession();
    constexpr std::size_t rows = 257;
    std::vector<double> inputs(rows * 3), prices(rows), gradients(rows * 3);
    for (std::size_t i = 0; i < rows; ++i) {
        inputs[3*i] = 100.0;
        inputs[3*i+1] = 50.0;
        inputs[3*i+2] = -0.02 + static_cast<double>(i) * 0.0005;
    }
    session.evaluate(inputs, prices, gradients);
    for (std::size_t i = 0; i < rows; ++i) {
        const double r = inputs[3*i+2], d = std::exp(-r);
        const auto risk = second.rateRisk(100.0, 50.0, r);
        check(prices[i], 100*d + 50*d*d);
        check(gradients[3*i], d);
        check(gradients[3*i+1], d*d);
        check(gradients[3*i+2], -100*d - 100*d*d);
        check(risk.price, prices[i]);
        check(risk.slope, gradients[3*i+2]);
        check(risk.curvature, 100*d + 200*d*d);
    }
    std::cout << rows << " scenarios verified, " << bytes.size()
              << " model bytes, JIT " << (session.compiled() ? "active" : "inactive") << '\n';
}
