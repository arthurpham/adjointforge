#include <adjointforge/hvp.hpp>
#include <adjointforge/optimize.hpp>
#include "../examples/option_model.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Vector = std::vector<double>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void check(bool ok) {
    if (!ok) throw std::runtime_error("Dense Hessian contract");
}

template<class Error, class Call>
void rejects(Call call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a dense Hessian exception");
}

void compare(const af::Function& f, const Vector& point) {
    const auto n = f.inputCount();
    const af::SecondOrder scalar(f);
    auto w = scalar.createWorkspace();
    std::vector<Vector> reference(f.outputCount(), Vector(n*n, missing));
    for (std::size_t k = 0; k < f.outputCount(); ++k) scalar.hessian(w, point, reference[k], k);
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            const af::HvpAccelerator engine(f, target, mode);
            auto scratch = engine.createWorkspace();
            const auto rows = engine.width() + 1;
            Vector inputs(rows*n, 0), direction(rows*n, 1), values(rows), g(rows*n), hv(rows*n);
            for (std::size_t j = 0; j < inputs.size(); ++j) inputs[j] = point[j % n];
            for (std::size_t k = 0; k < f.outputCount(); ++k) {
                // Alternate lane layouts in the same workspace.
                engine.evaluate(scratch, inputs, direction, rows, values, g, hv, k);
                Vector result(n*n, missing);
                engine.hessian(scratch, point, result, k);
                for (std::size_t j = 0; j < result.size(); ++j)
                    check(std::abs(result[j] - reference[k][j]) <=
                          1e-11 * (1 + std::abs(reference[k][j])));
            }
        }
    }
}

void sizes() {
    for (std::size_t n : {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 33, 65}) {
        af::Recorder r;
        af::Scalar sum = 0.0, norm = 0.0;
        Vector point(n);
        for (std::size_t j = 0; j < n; ++j) {
            const auto x = r.input();
            point[j] = static_cast<double>(j%9) * 0.03125;
            sum += x * static_cast<double>(j+1);
            norm += af::fma(x, x, x);
        }
        const auto mixed = af::log1p(norm) + af::sin(sum) - (sum*norm)/3.0;
        const auto f = r.finalize({mixed, sum*sum, norm, mixed, 1.0});
        compare(f, point);
        compare(af::optimize(f), point);
    }
    compare(option::record(), {100.0, 95.0, 0.22, 0.05, 2.0});
}

void errors() {
    af::Recorder r;
    auto x = r.input();
    const af::HvpAccelerator engine(r.finalize({x*x, af::sqrt(x)}),
                                    af::Backend::automatic, af::Compilation::jit);
    auto w = engine.createWorkspace();
    Vector input{0}, matrix{3};
    rejects<std::invalid_argument>([&] { engine.hessian(w, input, input); });
    rejects<std::invalid_argument>([&] { engine.hessian(w, {}, matrix); });
    rejects<std::out_of_range>([&] { engine.hessian(w, input, matrix, 2); });
    rejects<std::domain_error>([&] { engine.hessian(w, {missing}, matrix); });
    check(matrix[0] == 3);
    engine.hessian(w, input, matrix);
    check(matrix[0] == 2);
    rejects<std::domain_error>([&] { engine.hessian(w, input, matrix, 1); });
    check(std::isnan(matrix[0]));
    engine.hessian(w, {4}, matrix, 1);
    check(matrix[0] == -0.03125);
    af::Recorder other;
    auto foreign = af::HvpAccelerator(other.finalize(other.input())).createWorkspace();
    rejects<std::invalid_argument>([&] { engine.hessian(foreign, input, matrix); });

    // A later group can fail after earlier columns have already been written.
    af::Recorder many;
    auto first = many.input();
    for (int j = 0; j < 15; ++j) (void)many.input();
    auto last = many.input();
    const af::HvpAccelerator late(many.finalize(first*first + 1e308 * (last*last)),
                                  af::Backend::automatic, af::Compilation::jit);
    auto scratch = late.createWorkspace();
    Vector h(17*17, 7);
    rejects<std::overflow_error>([&] { late.hessian(scratch, Vector(17), h); });
    for (double v : h) check(std::isnan(v));
}

void capacity() {
    if (sizeof(std::size_t) != 4) return;
    af::Recorder r;
    constexpr std::size_t count = 65536;
    for (std::size_t i = 0; i < count; ++i) (void)r.input();
    const af::HvpAccelerator engine(r.finalize(3.0));
    auto scratch = engine.createWorkspace();
    Vector matrix;
    rejects<std::length_error>([&] { engine.hessian(scratch, Vector(count), matrix); });
}
} // namespace

int main() {
    sizes();
    errors();
    capacity();
}
