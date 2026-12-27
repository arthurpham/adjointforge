#include <pricing.hpp>
#include <cmath>

#ifdef EXPECTED_BITS
static_assert(sizeof(void*) * 8 == EXPECTED_BITS, "Unexpected consumer target width");
#endif

bool check(double cash, double rate) {
    const auto value = pricing::price(cash, rate);
    const auto quote = pricing::priceWithRisk(cash, rate);
    const auto saved = pricing::checkpointRisk(cash, rate);
    const auto sparse = pricing::sparseRisk(cash, rate);
    return std::abs(sparse.value - value) < 1e-12 &&
           std::abs(sparse.dCash - quote.dCash) < 1e-12 &&
           std::abs(sparse.dRate - quote.dRate) < 1e-12 &&
           std::abs(saved.value - value) < 1e-12 &&
           std::abs(saved.dCash - quote.dCash) < 1e-12 &&
           std::abs(saved.dRate - quote.dRate) < 1e-12 &&
           std::abs(quote.value - value) < 1e-12 &&
           std::abs(pricing::compactPrice(cash, rate) - value) < 1e-12 &&
           std::abs(pricing::rateCurvature(cash, rate) - 4.0 * value) < 1e-12 &&
           std::abs(quote.dCash - std::exp(-2.0 * rate)) < 1e-12 &&
           std::abs(quote.dRate + 2.0 * value) < 1e-12;
}

int main() {
    return check(100.0, 0.05) && check(75.0, -0.01) ? 0 : 1;
}
