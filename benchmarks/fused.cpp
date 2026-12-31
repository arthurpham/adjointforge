#include <adjointforge/hvp.hpp>
#include <adjointforge/jvp.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
constexpr std::size_t factors = 17;

double weight(std::size_t i) {
    return (i % 2 ? -1.0 : 1.0) * (1.0 + static_cast<double>(i) / 16.0);
}

// A polynomial regression proxy for a portfolio of long and short positions.
// Each factor also interacts with its next neighbor, wrapping at the end.
af::Function record(bool repeated) {
    af::Recorder r;
    std::array<af::Scalar, factors> x;
    for (auto& level : x) level = r.input();
    af::Scalar total = 0.0;
    for (std::size_t i = 0; i < factors; ++i) {
        const auto v = x[i];
        auto leg = af::fma(v, v, v);
        for (double coefficient : {0.125, -1.25, -0.75, 0.25})
            leg = af::fma(leg, v, coefficient);
        if (repeated) {
            // Same polynomial, with both orders of a repeated addend.
            const auto delta = weight(i) - 1.0;
            total = total + (i%2 ? af::fma(delta, leg, leg) : af::fma(leg, delta, leg));
        } else {
            total = af::fma(weight(i), leg, total);
        }
        total = af::fma(v, x[(i + 1) % factors], total);
    }
    return r.finalize(total);
}

struct Scenarios {
    Buffer x, direction, values, gradients, tangents, products;
    explicit Scenarios(std::size_t rows) : x(rows * factors), direction(x.size()), values(rows),
                                            gradients(x.size()), tangents(rows), products(x.size()) {}
};

// Evaluate the expanded polynomial and its derivatives independently.
// The Hessian consists of a diagonal and two cyclic neighbor contributions.
void reference(Scenarios& s, std::size_t row) {
    const auto offset = row * factors;
    for (std::size_t i = 0; i < factors; ++i) {
        const auto k = offset + i;
        const auto prev = offset + (i + factors - 1) % factors;
        const auto next = offset + (i + 1) % factors;
        const double x = s.x[k], x2 = x*x, x3 = x2*x, x4 = x2*x2, x5 = x4*x;
        const double p = x3*x3 + x5 + 0.125*x3 - 1.25*x2 - 0.75*x + 0.25;
        const double dp = 6*x5 + 5*x4 + 0.375*x2 - 2.5*x - 0.75;
        const double d2p = 30*x4 + 20*x3 + 0.75*x - 2.5;
        s.values[row] += weight(i)*p + x*s.x[next];
        s.gradients[k] = weight(i)*dp + s.x[prev] + s.x[next];
        s.tangents[row] += s.gradients[k]*s.direction[k];
        s.products[k] = weight(i)*d2p*s.direction[k] + s.direction[prev] + s.direction[next];
    }
}

void check(const Buffer& got, const Buffer& expected, const std::string& field) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!(std::abs(got.at(i) - expected[i]) <= 2e-12 * (1.0 + std::abs(expected[i]))))
            throw std::runtime_error(field + " mismatch at element " + std::to_string(i));
}

void benchmark(std::size_t rows, std::size_t samples, bool repeated) {
    const auto f = record(repeated);
    Scenarios s(rows);
    std::mt19937 engine(991);
    auto draw = [&] { return static_cast<double>(engine() % 16385) / 8192.0 - 1.0; };
    for (std::size_t i = 0; i < s.x.size(); ++i) {
        s.x[i] = 0.875 * draw();
        s.direction[i] = 0.01 * draw();
    }
    for (std::size_t i = 0; i < rows; ++i) reference(s, i);
    std::cout << (repeated ? "Repeated addends" : "Regression portfolio")
              << ", rows " << rows << ", inputs " << factors
              << ", nodes " << f.nodeCount() << ", samples " << samples
              << "\nRunner                 Operation    Lanes   Code bytes    ns/row   Checksum\n";
    Buffer y(rows), g(s.x.size()), t(rows), h(s.x.size()), times(samples);
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        const std::string name = af::backendName(target);
        if (!af::isAvailable(target)) {
            std::cout << name << " skipped (backend unavailable)\n";
            continue;
        }
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            if (target == af::Backend::scalar && mode == af::Compilation::jit) continue;
            const af::Accelerator first(f, target, mode);
            const af::JvpAccelerator forward(f, target, mode);
            const af::HvpAccelerator second(f, target, mode);
            auto prices = first.createWorkspace(af::WorkspaceMode::valuesOnly);
            auto reverse = first.createWorkspace();
            auto jvp = forward.createWorkspace();
            auto hvp = second.createWorkspace();
            auto measure = [&](const auto& plan, const std::string& op, auto evaluate) {
                const bool product = op == "HVP";
                const bool gradient = product || op == "gradient";
                const bool tangent = op == "JVP";
                if (mode == af::Compilation::jit && !plan.compiled()) {
                    std::cout << name << " JIT " << op << " skipped (no native code generated)\n";
                    return;
                }
                const auto label = name + (plan.compiled() ? " JIT" : " interpreted");
                double checksum = 0.0;
                for (std::size_t i = 0; i <= samples; ++i) {
                    for (auto* buf : {&y, &g, &t, &h})
                        std::fill(buf->begin(), buf->end(), std::numeric_limits<double>::quiet_NaN());
                    const auto start = std::chrono::steady_clock::now();
                    evaluate();
                    const std::chrono::duration<double, std::nano> elapsed =
                        std::chrono::steady_clock::now() - start;
                    check(y, s.values, label + " value");
                    if (gradient) check(g, s.gradients, label + " gradient");
                    if (tangent) check(t, s.tangents, label + " tangent");
                    if (product) check(h, s.products, label + " HVP");
                    if (!i) continue; // Warm-up.
                    times[i-1] = elapsed.count() / static_cast<double>(rows);
                    checksum += y[i] + (gradient ? g[i] : 0.0) + (tangent ? t[i] : 0.0)
                                + (product ? h[i] : 0.0);
                }
                std::sort(times.begin(), times.end());
                std::cout << std::left << std::setw(23) << label << std::setw(12) << op
                          << std::right << std::setw(6) << plan.width() << std::setw(13) << plan.codeBytes()
                          << std::fixed << std::setprecision(2) << std::setw(10) << times[samples / 2]
                          << "   " << std::setprecision(10) << checksum << '\n';
            };
            measure(first, "value", [&] { first.evaluate(prices, s.x, rows, y); });
            measure(first, "gradient", [&] { first.evaluate(reverse, s.x, rows, y, &g); });
            measure(forward, "JVP", [&] {
                forward.evaluate(jvp, s.x, s.direction, rows, y, t);
            });
            measure(second, "HVP", [&] {
                second.evaluate(hvp, s.x, s.direction, rows, y, g, h);
            });
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    bool smoke = false, repeated = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--smoke" && !smoke) smoke = true;
        else if (flag == "--repeated" && !repeated) repeated = true;
        else {
            std::cerr << "Usage: adjointforge_fused_benchmark [--repeated] [--smoke]\n";
            return 2;
        }
    }
    benchmark(smoke ? 67 : 2051, smoke ? 1 : 7, repeated);
}
