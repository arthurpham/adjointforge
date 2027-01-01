#include <adjointforge/hvp.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/second_order.hpp>
#include "../examples/option_model.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Index = std::size_t;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

struct Results {
    Buffer values, gradients, products;

    Results(Index rows, Index n)
        : values(rows, missing), gradients(rows*n, missing), products(rows*n, missing) {}
};

void compare(const Buffer& actual, const Buffer& expected, Index columns, const char* field,
             bool scaled) {
    for (Index i = 0; i < expected.size(); ++i) {
        const double x = actual[i], y = expected[i];
        // An absolute tolerance could hide a dropped, but representable, tail.
        const double limit = 2e-12 * (std::abs(y) + (scaled ? 0.0 : 1.0));
        if (std::abs(x-y) <= limit) continue;
        std::cerr << std::setprecision(17) << field << " row=" << i/columns
                  << " column=" << i%columns << " expected " << y << ", got " << x << '\n';
        throw std::runtime_error("Batched second derivative mismatch");
    }
}

// Build the reference independently for each row and output. Reuse the same
// accelerated workspace across outputs, including duplicates and constants.
void exercise(const char* label, const af::Function& f, Index rows, const Buffer& inputs,
              const Buffer& directions, bool scaled = false) {
    const Index n = f.inputCount();
    if (inputs.size() != n*rows || directions.size() != n*rows)
        throw std::logic_error("Invalid scenario data");
    const af::SecondOrder scalar(f);
    auto scratch = scalar.createWorkspace();
    std::vector<Results> expected(f.outputCount(), Results(rows, n));
    Buffer point(n), direction(n), gradient(n), product(n);
    for (Index row = 0; row < rows; ++row) {
        for (Index j = 0; j < n; ++j) {
            point[j] = inputs[row*n+j];
            direction[j] = directions[row*n+j];
        }
        for (Index k = 0; k < expected.size(); ++k) {
            auto& e = expected[k];
            e.values[row] = scalar.evaluate(scratch, point, direction, gradient, product, k);
            for (Index j = 0; j < n; ++j) {
                e.gradients[row*n+j] = gradient[j];
                e.products[row*n+j] = product[j];
            }
        }
    }

    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                        af::Backend::avx512, af::Backend::automatic}) {
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            const af::HvpAccelerator a(f, target, mode);
            const af::Accelerator first(f, target);
            if (a.backend() != first.backend() || a.width() != first.width() ||
                (a.compiled() && (mode == af::Compilation::interpret || a.width() == 1)))
                throw std::runtime_error("Unexpected batched HVP dispatch");
            auto w = a.createWorkspace();
            for (Index k = 0; k < expected.size(); ++k) {
                try {
                    Results out(rows, n);
                    a.evaluate(w, inputs, directions, rows, out.values, out.gradients, out.products, k);
                    compare(out.values, expected[k].values, 1, "value", scaled);
                    compare(out.gradients, expected[k].gradients, n, "gradient", scaled);
                    compare(out.products, expected[k].products, n, "product", scaled);
                } catch (...) {
                    std::cerr << label << " rows=" << rows << " output=" << k
                              << " target=" << af::backendName(target)
                              << " backend=" << af::backendName(a.backend())
                              << " jit=" << (mode == af::Compilation::jit)
                              << " compiled=" << a.compiled() << '\n';
                    throw;
                }
            }
        }
    }
}

void primitives() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), z = r.input();
    const auto u = 0.5 + x*x + 0.125*y*z, v = y*z - 0.25*x;
    const auto f = r.finalize({
        -u, af::exp(u), af::log(u), af::sqrt(u), af::expm1(u), af::log1p(v),
        af::sin(u), af::cos(u), af::tan(u), af::atan(u), af::sinh(v), af::cosh(u),
        af::tanh(v), af::abs(v), af::erf(u), af::erfc(u), af::normal_pdf(v),
        af::normal_cdf(u), u+v, u-v, u*v, v/u, u/2.0, 3.0/u,
        af::pow(u, v), af::pow(-u, 3.0), af::pow(1.75, v), af::atan2(u, v),
        af::hypot(u, v), af::fma(u, v, x*z), af::fma(u, u, u), af::fma(u, v, u),
        af::fma(u, v, v), u/u, u-u, af::atan2(u, u), af::hypot(v, v), af::pow(u, u),
        u + (0.5 + x*x + 0.125*y*z), u, u, x, 2.0
    });
    constexpr Index rows = 23;
    Buffer inputs(rows*3), directions(rows*3);
    for (Index i = 0; i < inputs.size(); ++i) {
        inputs[i] = (static_cast<double>((i*11) % 25) - 12) / 16;
        directions[i] = i/3 == 4 ? 0.0 : (static_cast<double>((i*7) % 19) - 9) / 8;
    }
    exercise("primitives", f, rows, inputs, directions);
    exercise("optimized", af::optimize(f), rows, inputs, directions);
}

void rootDenominator() {
    // All lanes have a nonzero direction, so the vector path is exercised
    // even when one exceptional lane would normally trigger scalar replay.
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize({af::sqrt(x), af::log(x), af::log1p(x)});
    constexpr Index rows = 24;
    Buffer inputs(rows), directions(rows);
    for (Index i = 0; i < rows; ++i) {
        const double y = static_cast<double>(i%7 + 1) * 0.5;
        inputs[i] = y*y;
        directions[i] = i%2 ? 0.25 : -0.5;
    }
    inputs[8] = 0.521484375;
    directions[8] = 0.2001953125;
    exercise("nonzero root curvature", f, rows, inputs, directions);
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            const af::HvpAccelerator a(f, target, mode);
            auto w = a.createWorkspace();
            Results out(rows, 1);
            a.evaluate(w, inputs, directions, rows, out.values, out.gradients, out.products);
            for (Index i = 0; i < rows; ++i) {
                const double expected = -0.25 * directions[i] / (inputs[i] * std::sqrt(inputs[i]));
                if (!(std::abs(out.products[i] - expected) <= 2e-12 * std::abs(expected)))
                    throw std::runtime_error("Root derivative requires the cubic denominator");
            }
        }
    }
}

void selectors() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), a = x*x, b = y*y;
    const auto root = af::sqrt(x);
    // At zero, neither the inactive arms nor the predicate may differentiate
    // sqrt. The 1.5 power has a finite gradient but singular second derivative.
    const auto f = r.finalize({
        af::select(x > 0.0, root, b), af::select(x != 0.0, af::pow(x, 1.5), b),
        af::select(root < y, a, b), af::select(x >= y, a, b), af::select(x == y, a, b),
        af::select(x <= y, b, a), (af::max)(a, b), (af::min)(b, a), af::abs(x-y),
        af::hypot(x, y), af::pow(x, 2.0), (af::min)(-1.0, root), (af::max)(b, -root)
    });
    Buffer inputs, directions;
    for (unsigned i = 0; i < 19; ++i) {
        const double xval = i%3 ? static_cast<double>(i%5) : -0.0;
        inputs.insert(inputs.end(), {xval, i%2 ? xval : 2.0-xval});
        directions.insert(directions.end(), {1.0 + i/8.0, -3.0});
    }
    exercise("ties and inactive paths", f, 19, inputs, directions);
    const auto ratios = r.finalize({af::select(y > 0.0, y/(x+1.0), 0.0),
                                    af::select(y < 0.0, 0.5/(x+1.0), y)});
    exercise("masked ratios", ratios, 19, inputs, directions);

    // Differentiating the unused arm on zero lanes would overflow. The next
    // output ignores x completely while the first needs it on selected lanes.
    const auto guarded = r.finalize({af::select(x > 0.0, x*1e250, b), b});
    for (Index i = 0; i < inputs.size(); i += 2)
        if (inputs[i] == 0.0) directions[i] = 1e250;
    exercise("masked tangent overflow", guarded, 19, inputs, directions);
}

void wide() {
    af::Recorder r;
    af::Scalar sum = 0.0, squares = 0.0;
    for (Index j = 0; j < 17; ++j) {
        const auto x = r.input();
        if (j == 9) continue; // unused input in an interior tile
        sum += static_cast<double>(j+1)*x;
        squares += x*x;
    }
    const auto f = r.finalize({sum*sum + squares, sum, squares});
    for (Index rows : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 16u, 17u}) {
        Buffer inputs(rows*17), directions(rows*17);
        for (Index i = 0; i < inputs.size(); ++i) {
            // At a stationary point the gradient is zero but curvature is not.
            inputs[i] = i/17 % 3 ? (static_cast<double>(i%13) - 6) / 16 : 0.0;
            directions[i] = (static_cast<double>(i%11) - 5) / 4;
        }
        exercise("wide quadratic", f, rows, inputs, directions);
    }
    af::Recorder constant;
    exercise("no inputs", constant.finalize(3.0), 19, {}, {});
}

void extremes() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto quotient = r.finalize({x/y, af::hypot(x,y), af::atan2(x,y)});
    Buffer inputs, directions, tails, weights;
    for (unsigned i = 0; i < 19; ++i) {
        const double t = i%2 ? 1e-150 : 1e150;
        inputs.insert(inputs.end(), {t, t});
        directions.insert(directions.end(), {t, i%3 ? 2*t : t});
        tails.push_back(i%2 ? -800.0 : -699.0);
        weights.push_back(i%3 ? 1e300 : -1e300);
    }
    exercise("scaled ratios", quotient, 19, inputs, directions, true);
    af::Recorder tail;
    const auto t = tail.input();
    exercise("exponential underflow", tail.finalize(1e300*af::exp(t)), 19, tails, weights, true);
    for (Index i = 0; i < tails.size(); ++i)
        tails[i] = weights[i] = i%2 ? 1e-200 : 1e200;
    exercise("scaled unary", tail.finalize({af::log(t), af::sqrt(t), af::atan(t)}),
             19, tails, weights, true);
}

void options() {
    Buffer inputs, directions;
    for (unsigned i = 0; i < 29; ++i) {
        inputs.insert(inputs.end(), {80.0 + i*1.5, 100.0, 0.15 + 0.04*(i%5),
                                     -0.02 + 0.01*(i%7), 0.5 + 0.25*(i%9)});
        directions.insert(directions.end(), {i%2 ? 1.0 : -2.0, -0.5, 0.03, -0.02, 0.05});
    }
    exercise("call and put", option::record(), 29, inputs, directions);
}
} // namespace

int main() {
    primitives();
    rootDenominator();
    selectors();
    wide();
    extremes();
    options();
}
