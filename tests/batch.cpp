#include <adjointforge/batch.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;

namespace {
using Buffer = std::vector<double>;

void check(bool valid) {
    if (!valid) throw std::runtime_error("Batch evaluation mismatch");
}

void near(double actual, double expected) {
    check(std::abs(actual - expected) <= 1e-12 * (1.0 + std::abs(expected)));
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected batch error");
}

void portfolio() {
    af::Recorder r;
    auto cash = r.input();
    auto rate = r.input();
    auto years = r.input();
    auto pv = cash * exp(-rate * years);
    const auto f = r.finalize({pv, cash - pv});
    auto w = f.createWorkspace();
    const Buffer inputs{100, 0.05, 2, 200, -0.02, 0.5, 150, 0, 3};
    Buffer values(6), gradients(9);
    af::evaluateBatch(f, w, inputs, 3, values, &gradients, 1);
    for (std::size_t row = 0; row < 3; ++row) {
        const auto i = row * 3;
        const double df = std::exp(-inputs[i + 1] * inputs[i + 2]);
        const double price = inputs[i] * df;
        near(values[2 * row], price);
        near(values[2 * row + 1], inputs[i] - price);
        near(gradients[i], 1 - df);
        near(gradients[i + 1], inputs[i + 2] * price);
        near(gradients[i + 2], inputs[i + 1] * price);
    }
    const auto saved = values;
    af::evaluateBatch(f, w, inputs, 3, values, &gradients);
    near(gradients[0], std::exp(-0.1));
    af::evaluateBatch(f, w, inputs, 3, values);
    check(values == saved);
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
}

void validation() {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    const auto f = r.finalize({x, y});
    auto w = f.createWorkspace();
    Buffer inputs{1, 2}, values{3, 4}, gradients{5, 6}, empty;
    auto invalid = [&](Buffer& in, Buffer& out, Buffer& grad) {
        rejects<std::invalid_argument>([&] { af::evaluateBatch(f, w, in, 1, out, &grad); });
    };
    auto wrong = r.finalize({y, x}).createWorkspace();
    rejects<std::invalid_argument>([&] { af::evaluateBatch(f, wrong, inputs, 1, values); });
    invalid(inputs, inputs, gradients);
    invalid(inputs, values, inputs);
    invalid(inputs, values, values);
    invalid(empty, values, gradients);
    invalid(inputs, empty, gradients);
    invalid(inputs, values, empty);
    rejects<std::out_of_range>([&] { af::evaluateBatch(f, w, inputs, 1, values, &gradients, 2); });
    const auto huge = (std::numeric_limits<std::size_t>::max)() / 2 + 2;
    rejects<std::length_error>([&] { af::evaluateBatch(f, w, inputs, huge, values); });
    check(inputs == Buffer{1, 2} && values == Buffer{3, 4} && gradients == Buffer{5, 6});
    Buffer out, grad;
    af::evaluateBatch(f, w, empty, 0, out, &grad);

    af::Recorder constants;
    const auto fixed = constants.finalize(constants.constant(17));
    auto wc = fixed.createWorkspace();
    af::evaluateBatch(fixed, wc, empty, 2, values, &grad);
    check(values == Buffer{17, 17});
}

void recovery() {
    af::Recorder r;
    auto x = r.input();
    const auto f = r.finalize({x, sqrt(x)});
    auto w = f.createWorkspace();
    Buffer inputs{4, 0, 9}, values(6), gradients(3);
    af::evaluateBatch(f, w, inputs, 3, values); // sqrt(0) has a value.
    check(values[3] == 0 && values[5] == 3);
    // Fail during reverse, forward and input validation, respectively.
    for (double bad : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
        inputs[1] = bad;
        rejects<std::domain_error>([&] {
            af::evaluateBatch(f, w, inputs, 3, values, &gradients, 1);
        });
        check(values[0] == 4 && values[1] == 2 && gradients[0] == 0.25);
        for (std::size_t i = 2; i < values.size(); ++i) check(std::isnan(values[i]));
        check(std::isnan(gradients[1]) && std::isnan(gradients[2]));
        inputs[1] = 1;
        af::evaluateBatch(f, w, inputs, 3, values, &gradients, 1);
        check(values[3] == 1 && values[5] == 3 && gradients[1] == 0.5);
        near(gradients[2], 1.0 / 6.0);
    }
}
} // namespace

int main() {
    portfolio();
    validation();
    recovery();
}
