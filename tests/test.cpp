#include <adjointforge/adjointforge.hpp>
#include <iostream>

#ifdef EXPECTED_BITS
static_assert(sizeof(void*) * 8 == EXPECTED_BITS, "Unexpected target width");
#endif

void near(double actual, double expected) {
    if (!(std::abs(actual - expected) <= 1e-12 * (1 + std::abs(expected))))
        throw std::runtime_error("Numerical mismatch");
}

template<class F>
void rejects(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}

int main() {
    adjointforge::Tape tape, other;
    auto x = tape.input();
    auto y = tape.input();
    auto discount = (tape.constant(0) - y * tape.constant(2)).exp();
    auto pv = x * discount;
    for (double rate : {0.05, -0.02, 0.0}) {
        auto r = tape.evaluate(pv, {100, rate});
        const double df = std::exp(-2 * rate);
        near(r.value, 100 * df);
        near(r.gradient.at(0), df);
        near(r.gradient.at(1), -200 * df);
    }
    auto square = x * x;
    auto r = tape.evaluate((square + square) / y.log(), {3, std::exp(1.0)});
    near(r.value, 18);
    near(r.gradient.at(0), 12);
    near(r.gradient.at(1), -18 / std::exp(1.0));
    near(tape.evaluate(x, {3, 5}).gradient.at(1), 0);
    rejects([&] { tape.evaluate(pv, {1}); });
    auto foreign = other.input();
    rejects([&] { (void)(x + foreign); });
    rejects([&] { tape.evaluate(foreign, {1, 2}); });
    std::cout << "Passed on " << sizeof(void*) * 8 << "-bit target\n";
}
