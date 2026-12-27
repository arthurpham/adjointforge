#include <adjointforge/second_order.hpp>
#include <adjointforge/optimize.hpp>
#include "../examples/option_model.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;

namespace {
using Vector = std::vector<double>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void check(double actual, double expected, const char* quantity, std::size_t output,
           std::size_t index, double tolerance = 1e-10) {
    if (!(std::abs(actual - expected) <= tolerance * (1.0 + std::abs(expected)))) {
        std::cerr << std::setprecision(17) << quantity << " output=" << output
                  << " index=" << index << " expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("Curvature mismatch");
    }
}

// Compare every output with ordinary first-order replay. Differencing its
// gradients tests the product independently of the dense Hessian routine.
void smooth(const af::Function& f, const Vector& point, const Vector& direction) {
    const af::SecondOrder model(f);
    auto w = model.createWorkspace();
    auto center = f.createWorkspace(), upper = f.createWorkspace(), lower = f.createWorkspace();
    constexpr double h = 1e-5;
    const auto n = point.size();
    auto plus = point, minus = point;
    for (std::size_t i = 0; i < n; ++i) {
        plus[i] += h * direction[i];
        minus[i] -= h * direction[i];
    }
    center.setInputs(point);
    upper.setInputs(plus);
    lower.setInputs(minus);
    f.forward(center);
    f.forward(upper);
    f.forward(lower);
    for (std::size_t k = 0; k < f.outputCount(); ++k) {
        f.reverse(center, k);
        f.reverse(upper, k);
        f.reverse(lower, k);
        Vector gradient(n, missing), product(n, missing), matrix(n*n, missing);
        const auto value = model.evaluate(w, point, direction, gradient, product, k);
        check(value, center.value(k), "value", k, 0);
        model.hessian(w, point, matrix, k);
        double slope = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            check(gradient[i], center.gradient(i), "gradient", k, i);
            slope += direction[i] * gradient[i];
            const auto fd = (upper.gradient(i) - lower.gradient(i)) / (2 * h);
            check(product[i], fd, "gradient difference", k, i, 2e-7);
            double projected = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                check(matrix[i*n+j], matrix[j*n+i], "symmetry", k, i*n+j);
                projected += matrix[i*n+j] * direction[j];
            }
            check(product[i], projected, "matrix times direction", k, i);
        }
        check(slope, (upper.value(k) - lower.value(k)) / (2 * h), "slope", k, 0, 2e-7);
    }
}

void operations() {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto z = r.input();
    // Two non-linear inner functions exercise both terms of the chain rule.
    auto u = x*x + 0.25*y*z;
    auto v = x*y - z;
    const auto f = r.finalize({
        -u, af::exp(u), af::log(u), af::sqrt(u), af::expm1(u), af::log1p(u),
        af::sin(u), af::cos(u), af::tan(u), af::atan(u), af::sinh(u), af::cosh(u),
        af::tanh(u), af::abs(v), af::erf(u), af::erfc(u), af::normal_pdf(u),
        af::normal_cdf(u), u + v, u - v, u * v, u / v, af::fma(u, v, x*z),
        af::pow(u, v), af::pow(-u, 3.0), af::pow(1.75, v), af::atan2(u, v),
        af::hypot(u, v), (af::min)(u, v), (af::max)(u, v), af::select(x > y, u, v),
        af::fma(u, u, u), u / u, af::atan2(v, v), u + (x*x + 0.25*y*z), u, u, x, 2.0
    });
    for (const auto& model : {f, af::optimize(f)}) {
        smooth(model, {0.75, 1.5, -0.5}, {-0.25, 0.75, 0.5});
        smooth(model, {0.875, -0.75, 0.5}, {0.5, -0.375, 0.875});
    }
}

// At a stationary point all first derivatives vanish. The second sweep must
// still accumulate the dense outer product and the extra diagonal term.
void stationary(std::size_t n) {
    af::Recorder r;
    af::Scalar linear = 0.0, squares = 0.0;
    Vector point(n), direction(n), gradient(n, missing), product(n, missing), matrix(n*n, missing);
    double projection = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        auto x = r.input();
        const auto weight = static_cast<double>(i+1);
        linear += weight*x;
        squares += x*x;
        direction[i] = i % 2 ? -0.5 : 1.0;
        projection += weight * direction[i];
    }
    const af::SecondOrder model(r.finalize(0.5*linear*linear + squares));
    auto w = model.createWorkspace();
    check(model.evaluate(w, point, direction, gradient, product), 0.0, "stationary value", 0, 0);
    model.hessian(w, point, matrix);
    for (std::size_t i = 0; i < n; ++i) {
        const auto weight = static_cast<double>(i+1);
        check(gradient[i], 0.0, "stationary gradient", 0, i);
        check(product[i], weight * projection + 2 * direction[i], "stationary product", 0, i);
        for (std::size_t j = 0; j < n; ++j) {
            const double expected = weight * static_cast<double>(j+1) + (i == j ? 2 : 0);
            check(matrix[i*n+j], expected, "quadratic Hessian", 0, i*n+j);
        }
    }
}

void ties() {
    // At a tie, check the selected branch directly. Central differences
    // would cross the boundary and measure a different quantity.
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto a = x*x, b = y*y;
    const af::SecondOrder model(r.finalize({(af::min)(a, b), (af::max)(b, a),
                                            af::select(x > y, a, b), af::select(x >= y, a, b)}));
    auto w = model.createWorkspace();
    Vector gradient(2), product(2);
    for (std::size_t k = 0; k < 4; ++k) {
        model.evaluate(w, {2.0, 2.0}, {1.0, -3.0}, gradient, product, k);
        const bool left = k == 0 || k == 3;
        check(product[0], left ? 2.0 : 0.0, "tie", k, 0);
        check(product[1], left ? 0.0 : -6.0, "tie", k, 1);
    }
}

void options() {
    const auto f = option::record();
    const af::SecondOrder model(f);
    auto w = model.createWorkspace();
    Vector matrix(25);
    for (const auto& point : {Vector{100, 100, 0.2, 0.05, 1}, Vector{80, 110, 0.45, -0.02, 3.5},
                              Vector{125, 100, 0.20, 0.0, 0.5}}) {
        smooth(f, point, {2.0, -0.5, 0.03, -0.02, 0.05});
        const auto s = point[0], k = point[1], vol = point[2], rate = point[3], t = point[4];
        const double width = vol * std::sqrt(t);
        const double d1 = (std::log(s/k) + (rate + 0.5*vol*vol)*t) / width;
        const double d2 = d1 - width;
        const double density = std::exp(-0.5*d1*d1) / std::sqrt(2.0 * std::acos(-1.0));
        for (std::size_t output = 0; output < 2; ++output) {
            model.hessian(w, point, matrix, output);
            check(matrix[0], density / (s*width), "gamma", output, 0);
            check(matrix[1], -density / (k*width), "spot-strike", output, 1);
            check(matrix[2], -density * d2 / vol, "vanna", output, 2);
            check(matrix[3], density * t / width, "spot-rate", output, 3);
            check(matrix[12], s*density*std::sqrt(t)*d1*d2/vol, "volga", output, 12);
        }
    }
}
} // namespace

int main() {
    operations();
    for (auto width : {1u, 2u, 7u, 16u, 33u}) stationary(width);
    ties();
    options();
}
