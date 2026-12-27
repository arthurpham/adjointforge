#include <adjointforge/acceleration.hpp>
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
constexpr std::array<double, 6> weights{1.0, -0.75, 0.6, 0.4, -0.5, 0.25};
constexpr std::size_t days = 21;
constexpr double annual = 252.0 / days;
constexpr double strike = 0.18;

// Each leg pays annualized realized volatility minus the contracted strike.
af::Function volatilitySwaps() {
    af::Recorder r;
    af::Scalar payoff = 0.0;
    for (double weight : weights) {
        af::Scalar sum = 0.0;
        for (std::size_t t = 0; t < days; ++t) {
            const auto change = log1p(r.input());
            sum += change * change;
        }
        payoff += weight * (sqrt(annual * sum) - strike);
    }
    return r.finalize(payoff);
}

void check(const Buffer& actual, const Buffer& expected, const std::string& label) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!(std::abs(actual.at(i) - expected[i]) <= 1e-11 * (1.0 + std::abs(expected[i]))))
            throw std::runtime_error(label + " mismatch at element " + std::to_string(i));
}

void benchmark(std::size_t rows, std::size_t samples) {
    const auto f = volatilitySwaps();
    Buffer inputs(rows * f.inputCount()), payoff(rows), risk(inputs.size());
    std::mt19937 rng(1731);
    // Independent reference via a Euclidean norm and closed-form partials.
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t leg = 0; leg < weights.size(); ++leg) {
            const auto first = (row * weights.size() + leg) * days;
            double norm = 0.0;
            for (std::size_t t = 0; t < days; ++t) {
                const double change = (static_cast<double>(rng() % 60001) - 30000.0) * 1e-6;
                inputs[first + t] = change;
                norm = std::hypot(norm, std::log1p(change));
            }
            const double vol = std::sqrt(annual) * norm;
            payoff[row] += weights[leg] * (vol - strike);
            for (std::size_t t = 0; t < days; ++t) {
                const double x = inputs[first + t];
                risk[first + t] = weights[leg] * annual * std::log1p(x) / (vol * (1.0 + x));
            }
        }
    }

    std::cout << "Volatility swaps, rows " << rows << ", inputs " << f.inputCount()
              << ", nodes " << f.nodeCount() << ", samples " << samples
              << "\nRunner                Code bytes    Forward ns/row    Forward+reverse ns/row    Checksum\n";
    Buffer values(rows), gradient(inputs.size());
    auto measure = [&](const std::string& name, std::size_t bytes, auto evaluate) {
        double checksum = 0.0;
        auto median = [&](Buffer* derivatives) {
            const auto missing = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), missing);
            if (derivatives) std::fill(gradient.begin(), gradient.end(), missing);
            evaluate(derivatives);
            check(values, payoff, name + " payoff");
            if (derivatives) check(gradient, risk, name + " gradient");

            Buffer times(samples);
            for (std::size_t i = 0; i < samples; ++i) {
                const auto start = std::chrono::steady_clock::now();
                evaluate(derivatives);
                const std::chrono::duration<double, std::nano> elapsed =
                    std::chrono::steady_clock::now() - start;
                times[i] = elapsed.count() / static_cast<double>(rows);
                checksum += values[i];
                if (derivatives) checksum += gradient[i * f.inputCount() + i];
            }
            std::sort(times.begin(), times.end());
            return times[samples / 2];
        };
        const double forward = median(nullptr);
        const double both = median(&gradient);
        std::cout << std::left << std::setw(21) << name << std::right << std::setw(11) << bytes
                  << std::fixed << std::setprecision(2) << std::setw(18) << forward
                  << std::setw(26) << both << "    " << std::setprecision(8) << checksum << '\n';
    };

    auto w = f.createWorkspace();
    measure("scalar", 0, [&](Buffer* g) { af::evaluateBatch(f, w, inputs, rows, values, g); });
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        const std::string name = af::backendName(target);
        if (!af::isAvailable(target)) {
            std::cout << name << " skipped (backend unavailable)\n";
            continue;
        }
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            const af::Accelerator a(f, target, mode);
            if (a.backend() != target) throw std::runtime_error("Unexpected backend fallback");
            if (mode == af::Compilation::jit && !a.compiled()) {
                std::cout << name << " JIT skipped (no native code generated)\n";
                continue;
            }
            auto scratch = a.createWorkspace();
            measure(name + (a.compiled() ? " JIT" : " interpreted"), a.codeBytes(),
                    [&](Buffer* g) { a.evaluate(scratch, inputs, rows, values, g); });
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_transform_benchmark [--smoke]\n";
        return 2;
    }
    benchmark(smoke ? 131 : 2051, smoke ? 1 : 7);
}
