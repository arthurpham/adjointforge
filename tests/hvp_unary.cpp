#include <adjointforge/hvp.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
constexpr auto jit = af::Compilation::jit;
constexpr std::size_t rows = 19;

void close(double actual, double expected) {
    // Relative only, so losing a representable tail to zero fails the test.
    if (!(std::abs(actual - expected) <= 5e-12 * std::abs(expected))) {
        std::cerr << "Expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("Incorrect unary derivative");
    }
}

void compare(const af::Function& f, af::Backend target, const Buffer& inputs, const Buffer& d) {
    const af::HvpAccelerator plan(f, target, jit);
    auto scratch = plan.createWorkspace();
    const auto n = f.inputCount();
    Buffer values(rows), gradients(rows*n), products(rows*n);
    plan.evaluate(scratch, inputs, d, rows, values, gradients, products);
    const af::SecondOrder scalar(f);
    auto w = scalar.createWorkspace();
    Buffer point(n), direction(n), g(n), h(n);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            point[j] = inputs[i*n+j];
            direction[j] = d[i*n+j];
        }
        close(values[i], scalar.evaluate(w, point, direction, g, h));
        for (std::size_t j = 0; j < n; ++j) {
            close(gradients[i*n+j], g[j]);
            close(products[i*n+j], h[j]);
        }
    }
}

void isolated(af::Backend target) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    Buffer inputs, directions;
    for (unsigned i = 0; i < rows; ++i) {
        inputs.insert(inputs.end(), {0.25 + 0.03125*i, 1.0 + 0.25*i});
        directions.insert(directions.end(), {i%3 ? 0.125*i : 0.0, 0.0});
    }
    for (auto op : {af::exp(x), af::log(x), af::log1p(x), af::sqrt(x), af::tan(x)}) {
        // A single unary node has no arithmetic neighbors to mask missing
        // native coverage. Multiplication then exposes the tangent as H d
        // in the second input's slot and the local curvature in the first.
        const af::HvpAccelerator plan(r.finalize(op), target, jit);
        if (!plan.compiledHvp()) throw std::runtime_error("Missing native unary tangent");
        compare(r.finalize(op*y), target, inputs, directions);
    }
    // A chain with shared arguments exercises temporary register pinning.
    const auto a = af::log1p(x), b = af::sqrt(x), c = af::exp(x);
    compare(r.finalize((af::tan(a) + af::log(b) + c*b + a*c)*y), target, inputs, directions);
}

void guards(af::Backend target) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    Buffer inputs, directions;
    for (unsigned i = 0; i < rows; ++i) {
        // Forward exp(-800) rounds to zero. A large direction recovers a
        // nonzero mixed derivative even with ordinary values in nearby lanes.
        const double exponent = i%5 == 0 ? -800.0 : i%5 == 1 ? -700.0 : -0.5;
        inputs.insert(inputs.end(), {exponent, 0.25});
        directions.insert(directions.end(), {i%2 ? 1e300 : -1e300, 0.0});
    }
    compare(r.finalize(af::exp(x)*y), target, inputs, directions);

    // Every dense column must honor the same guard. The mixed partial
    // includes a large multiplier before exp and remains representable.
    const auto f = r.finalize(af::exp(1e300*x)*(1e300*y));
    const af::HvpAccelerator plan(f, target, jit);
    const af::SecondOrder scalar(f);
    auto w = plan.createWorkspace();
    auto s = scalar.createWorkspace();
    Buffer h(4), ref(4);
    for (double t : {-8e-298, -6.99e-298, -7.01e-298, -8e-298}) {
        const Buffer point{t, 0.25e-300};
        scalar.hessian(s, point, ref);
        plan.hessian(w, point, h);
        if (ref[1] == 0.0 || ref[2] == 0.0) throw std::runtime_error("Invalid scaled exponential fixture");
        for (unsigned i = 0; i < 4; ++i) close(h[i], ref[i]);
    }

    // Local curvature weights can overflow or underflow before division.
    for (unsigned i = 0; i < rows; ++i) {
        const double t = i%3 == 0 ? 1e-200 : i%3 == 1 ? 1e200 : 1.0;
        inputs[2*i] = inputs[2*i+1] = directions[2*i] = t;
    }
    compare(r.finalize(af::log(x)*y), target, inputs, directions);
    compare(r.finalize(af::sqrt(x)*y), target, inputs, directions);

    // Inactive square root derivatives stay valid at zero. Other lanes
    // in the same block still need their complete products.
    for (unsigned i = 0; i < rows; ++i) {
        inputs[2*i] = inputs[2*i+1] = directions[2*i] = i%3 ? 0.5 : 0.0;
    }
    compare(r.finalize(af::sqrt(x)*y), target, inputs, directions);
}
} // namespace

int main() {
    bool ran = false;
    af::Recorder r;
    const auto x = r.input();
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        if (!af::Accelerator(r.finalize(x*x), target, jit).compiled()) continue;
        isolated(target);
        guards(target);
        ran = true;
    }
    return ran ? 0 : 77;
}
