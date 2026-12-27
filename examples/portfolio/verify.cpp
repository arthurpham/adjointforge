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
    std::vector<double> shocks(rows * 3), riskPrices(rows), riskGradients(rows * 3), products(rows * 3);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto j = 3 * i;
        const double t = static_cast<double>(i);
        inputs[j] = 100.0 + 0.1 * t;
        inputs[j + 1] = 50.0 - 0.5 * t;
        inputs[j + 2] = -0.02 + 0.0005 * t;
        shocks[j] = 1.0 + 0.01 * t;
        shocks[j + 1] = -0.5 + 0.03 * t;
        shocks[j + 2] = 0.0001 - 0.000002 * t;
    }
    session.evaluate(inputs, prices, gradients);
    second.evaluateHvp(inputs, shocks, riskPrices, riskGradients, products);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto j = 3 * i;
        const double a = inputs[j], b = inputs[j + 1], r = inputs[j + 2];
        const double d = std::exp(-r), e = d * d;
        const double slope = -a * d - 2 * b * e;
        const double curvature = a * d + 4 * b * e;
        check(prices[i], a * d + b * e);
        check(gradients[j], d);
        check(gradients[j + 1], e);
        check(gradients[j + 2], slope);
        check(riskPrices[i], prices[i]);
        for (auto k = j; k < j + 3; ++k) check(riskGradients[k], gradients[k]);

        const double dr = shocks[j + 2];
        check(products[j], -d * dr);
        check(products[j + 1], -2 * e * dr);
        check(products[j + 2], -d * shocks[j] - 2 * e * shocks[j + 1] + curvature * dr);

        const auto risk = second.rateRisk(a, b, r);
        check(risk.price, prices[i]);
        check(risk.slope, slope);
        check(risk.curvature, curvature);
    }
    std::cout << rows << " scenarios verified, " << bytes.size()
              << " model bytes, pricing JIT " << (session.compiled() ? "active" : "inactive") << '\n';
}
