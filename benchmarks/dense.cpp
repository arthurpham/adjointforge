#include <adjointforge/hvp.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
constexpr std::size_t n = 33;
constexpr double strike = 100.0, maturity = 1.5, rate = 0.035;
constexpr double vol = 0.25, correlation = 0.4;
constexpr double basketVar = vol * vol * (correlation + (1.0 - correlation) / n);

// Equal-weight geometric basket call. Scale spots by the strike before multiplying.
af::Function basket() {
    af::Recorder r;
    af::Scalar product = 1.0;
    for (std::size_t i = 0; i < n; ++i) product *= r.input() * (1.0 / strike);
    const double sd = std::sqrt(basketVar * maturity);
    const auto logRatio = log(product) / n + (rate + 0.5 * (basketVar - vol * vol)) * maturity;
    const auto forward = strike * exp(logRatio);
    const auto d1 = logRatio / sd + 0.5 * sd;
    return r.finalize(std::exp(-rate * maturity) *
                      (forward * normal_cdf(d1) - strike * normal_cdf(d1 - sd)));
}

// Differentiate the call with respect to the basket forward, then apply
// the chain rule to its geometric mean in all pairs of component spots.
Buffer reference(const Buffer& spot) {
    double sum = 0.0;
    for (double x : spot) sum += std::log(x);
    const double variance = basketVar * maturity;
    const double forward = std::exp(sum / n + (rate - 0.5 * vol * vol) * maturity + 0.5 * variance);
    const double d1 = (std::log(forward / strike) + 0.5 * variance) / std::sqrt(variance);
    const double discount = std::exp(-rate * maturity);
    const double delta = discount * 0.5 * std::erfc(-d1 / std::sqrt(2.0));
    const double gamma = discount * std::exp(-0.5 * d1 * d1) /
                         (forward * std::sqrt(2.0 * std::acos(-1.0) * variance));
    Buffer matrix(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        const double fi = forward / (n * spot[i]);
        for (std::size_t j = 0; j < n; ++j) {
            const double fj = forward / (n * spot[j]);
            const double fij = fi / spot[j] * (1.0 / n - (i == j ? 1.0 : 0.0));
            matrix[i * n + j] = gamma * fi * fj + delta * fij;
        }
    }
    return matrix;
}

struct Scenario {
    Buffer spot, expected;
};

void benchmark(std::size_t count, std::size_t samples) {
    const auto f = basket();
    std::vector<Scenario> scenarios;
    for (std::size_t k = 0; k < count; ++k) {
        const double level = 85.0 + 30.0 * static_cast<double>(k) / static_cast<double>(count - 1);
        Buffer spot(n);
        for (std::size_t i = 0; i < n; ++i)
            spot[i] = level + static_cast<double>((17 * i + 5 * k) % 37) - 18.0;
        scenarios.push_back({spot, reference(spot)});
    }

    std::cout << "Basket call, inputs " << n << ", nodes " << f.nodeCount() << ", scenarios " << count
              << ", samples " << samples << "\nRunner                Lanes    us/matrix   Checksum\n";
    Buffer matrix(n * n), times(samples);
    auto measure = [&](const std::string& label, std::size_t width, auto evaluate) {
        for (const auto& s : scenarios) {
            std::fill(matrix.begin(), matrix.end(), std::numeric_limits<double>::quiet_NaN());
            evaluate(s.spot);
            for (std::size_t i = 0; i < n * n; ++i)
                if (!(std::abs(matrix.at(i) - s.expected[i]) <= 1e-13 + 1e-10 * std::abs(s.expected[i])))
                    throw std::runtime_error(label + " Hessian mismatch at (" +
                                             std::to_string(i / n) + ", " + std::to_string(i % n) + ")");
        }
        double checksum = 0.0;
        for (std::size_t sample = 0; sample < samples; ++sample) {
            const auto start = std::chrono::steady_clock::now();
            for (std::size_t k = 0; k < count; ++k) {
                evaluate(scenarios[k].spot);
                checksum += matrix[(k % n) * n + sample % n] + matrix.back();
            }
            const std::chrono::duration<double, std::micro> elapsed =
                std::chrono::steady_clock::now() - start;
            times[sample] = elapsed.count() / static_cast<double>(count);
        }
        std::sort(times.begin(), times.end());
        std::cout << std::left << std::setw(21) << label << std::right << std::setw(6) << width
                  << std::fixed << std::setprecision(2) << std::setw(13) << times[samples / 2]
                  << "   " << std::setprecision(10) << checksum << '\n';
    };

    const af::SecondOrder scalar(f);
    auto w = scalar.createWorkspace();
    measure("scalar", 1, [&](const Buffer& x) { scalar.hessian(w, x, matrix); });
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        const std::string name = af::backendName(target);
        if (!af::isAvailable(target)) {
            std::cout << name << " skipped (backend unavailable)\n";
            continue;
        }
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            const af::HvpAccelerator a(f, target, mode);
            if (a.backend() != target) throw std::runtime_error("Unexpected backend fallback");
            if (mode == af::Compilation::jit && !a.compiled()) {
                std::cout << name << " JIT skipped (no native code generated)\n";
                continue;
            }
            const auto label = name + (a.compiledHvp() ? " HVP JIT" :
                                       a.compiled() ? " first JIT" : " interpreted");
            auto scratch = a.createWorkspace();
            measure(label, a.width(), [&](const Buffer& x) { a.hessian(scratch, x, matrix); });
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_dense_benchmark [--smoke]\n";
        return 2;
    }
    benchmark(smoke ? 2 : 32, smoke ? 1 : 7);
}
