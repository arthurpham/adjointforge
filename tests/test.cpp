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

// Exact powers of two isolate range loss from rounding error.
void divisionRange() {
    adjointforge::Tape tape;
    auto x = tape.input();
    auto y = tape.input();
    auto ratio = x / y;
    auto scaled = [&](double a, double b, double seed, double dy) {
        auto shifted = ratio - tape.constant(a / b);
        auto r = tape.evaluate(shifted * tape.constant(seed), {a, b});
        if (r.value != 0.0 || r.gradient.at(0) != seed / b || r.gradient.at(1) != dy)
            throw std::runtime_error("Division pullback lost exponent range");
    };
    scaled(0x1p960, 0x1p400, 0x1p560, -0x1p720);      // product overflows
    scaled(0x1p-960, 0x1p-400, 0x1p-560, -0x1p-720); // product underflows
    scaled(0x1p-950, -0x1p150, 0x1p800, -0x1p-450);  // quotient rounds to zero
    scaled(6.0, -2.0, -3.0, 4.5);
}

int main() {
    divisionRange();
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
