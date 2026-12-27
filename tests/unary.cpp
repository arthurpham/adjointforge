#include <adjointforge/adjointforge.hpp>
#include <cmath>
#include <stdexcept>

namespace af = adjointforge;

namespace {
void near(double actual, double expected, const char* message, double rel = 2e-13) {
    if (!(std::abs(actual - expected) <= rel * std::abs(expected)))
        throw std::runtime_error(message);
}

void compare_with_standard_math() {
    af::Tape tape;
    auto x = tape.input();
    constexpr double point = 0.625;
    constexpr double h = 1e-5;
    auto check = [&](auto expression, double reference, const char* name) {
        const auto result = tape.evaluate(expression, {point});
        near(result.value, reference, name);
        const double upper = tape.evaluate(expression, {point + h}).value;
        const double lower = tape.evaluate(expression, {point - h}).value;
        near(result.gradient.at(0), (upper - lower) / (2 * h), name, 5e-9);
    };
    check(-x, -point, "negation");
    check(af::exp(x), std::exp(point), "exp");
    check(af::log(x), std::log(point), "log");
    check(af::sqrt(x), std::sqrt(point), "sqrt");
    check(af::expm1(x), std::expm1(point), "expm1");
    check(af::log1p(x), std::log1p(point), "log1p");
    check(af::sin(x), std::sin(point), "sin");
    check(af::cos(x), std::cos(point), "cos");
    check(af::tan(x), std::tan(point), "tan");
    check(af::atan(x), std::atan(point), "atan");
    check(af::sinh(x), std::sinh(point), "sinh");
    check(af::cosh(x), std::cosh(point), "cosh");
    check(af::tanh(x), std::tanh(point), "tanh");
    check(af::abs(x), std::abs(point), "abs");
    check(af::erf(x), std::erf(point), "erf");
    check(af::erfc(x), std::erfc(point), "erfc");
    check(af::normal_pdf(x), std::exp(-point * point / 2) / std::sqrt(2 * std::acos(-1.0)),
          "normal_pdf");
    check(af::normal_cdf(x), (1 + std::erf(point / std::sqrt(2.0))) / 2, "normal_cdf");
    near(af::normal_pdf(0.0), 0.3989422804014327, "double PDF");
    near(af::normal_cdf(0.0), 0.5, "double CDF");
}

void tails_and_small_arguments() {
    af::Tape tape;
    auto x = tape.input();
    near(tape.evaluate(af::expm1(x), {1e-18}).value, 1e-18, "tiny expm1");
    near(tape.evaluate(af::expm1(x), {-50.0}).gradient.at(0), std::exp(-50.0),
         "expm1 derivative near saturation");
    near(tape.evaluate(af::tanh(x), {30.0}).gradient.at(0), 4.0 * std::exp(-60.0),
         "tanh derivative near saturation");
    const auto cdf = tape.evaluate(af::normal_cdf(x), {-10.0});
    near(cdf.value, 7.619853024160526e-24, "lower tail probability");
    near(cdf.gradient.at(0), 7.694598626706419e-23, "lower tail density");
    auto scale = tape.constant(1e300);
    near(tape.evaluate(scale * af::normal_cdf(x), {-40.0}).gradient.at(0),
         1.4632702508383032e-48, "scaled normal tail");
    near(tape.evaluate(scale * af::erfc(x), {28.0}).gradient.at(0),
         -3.677741895927334e-41, "scaled erfc tail");
    near(tape.evaluate(scale * af::atan(x), {1e200}).gradient.at(0),
         1e-100, "scaled atan derivative");
    near(tape.evaluate(af::log1p(x), {1e-18}).value, 1e-18, "tiny log1p");
}

void boundaries() {
    af::Tape tape;
    auto x = tape.input();
    auto absolute = af::abs(x);
    near(tape.evaluate(absolute, {0.0}).gradient.at(0), 0.0, "abs at zero");
    near(tape.evaluate(absolute, {-2.0}).gradient.at(0), -1.0, "negative abs");
    auto root = af::sqrt(x);
    near(tape.evaluate(root - root, {0.0}).gradient.at(0), 0.0, "zero adjoint");
    auto rejects = [](auto op, double input) {
        af::Tape isolated;
        auto expression = op(isolated.input());
        try {
            isolated.evaluate(expression, {input});
        } catch (const std::domain_error&) {
            return;
        }
        throw std::runtime_error("Expected std::domain_error");
    };
    for (double input : {0.0, -1.0}) {
        rejects([](auto y) { return af::sqrt(y); }, input);
        rejects([](auto y) { return af::log(y); }, input);
        rejects([](auto y) { return af::log1p(y); }, input - 1.0);
    }
}
} // namespace

int main() {
    compare_with_standard_math();
    tails_and_small_arguments();
    boundaries();
}
