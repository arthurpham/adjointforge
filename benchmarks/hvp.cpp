#include <adjointforge/hvp.hpp>
#include <adjointforge/parallel.hpp>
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
constexpr std::size_t n = 24;
constexpr std::size_t sectorSize = 6;
constexpr double target = 1.0 / n;
constexpr double marketVariance = 0.0121, sectorVariance = 0.0064;
constexpr double dt = 0.5;

double specificVariance(std::size_t i) { return 0.01 + 0.001 * static_cast<double>(i); }
double payment(std::size_t i) { return 1.75 + (i + 1 == n ? 100.0 : 0.0); }

af::Function trackingVariance() {
    af::Recorder r;
    af::Scalar market, variance;
    std::array<af::Scalar, n / sectorSize> sectors{};
    for (std::size_t i = 0; i < n; ++i) {
        const auto active = r.input() - target;
        market += active;
        sectors[i / sectorSize] += active;
        variance += specificVariance(i) * active * active;
    }
    for (const auto& sector : sectors) variance += sectorVariance * sector * sector;
    return r.finalize(variance + marketVariance * market * market);
}

af::Function couponBond() {
    af::Recorder r;
    std::array<af::Scalar, n> rates;
    for (auto& rate : rates) rate = r.input();
    af::Scalar pv = 0.0;
    for (std::size_t i = n; i-- > 0;)
        pv = (pv + payment(i)) * exp(-dt * rates[i]);
    return r.finalize(pv);
}

struct Scenarios {
    Buffer x, direction, values, gradient, product;
    explicit Scenarios(std::size_t rows) : x(rows * n), direction(rows * n), values(rows),
                                           gradient(rows * n), product(rows * n) {}
};

// Dense covariance C gives a' C a, 2 C a and 2 C d for active weights a.
void varianceReference(Scenarios& s, std::size_t row) {
    const auto base = row * n;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double covariance = marketVariance;
            if (i / sectorSize == j / sectorSize) covariance += sectorVariance;
            if (i == j) covariance += specificVariance(i);
            s.gradient[base + i] += 2.0 * covariance * (s.x[base + j] - target);
            s.product[base + i] += 2.0 * covariance * s.direction[base + j];
        }
        s.values[row] += 0.5 * (s.x[base + i] - target) * s.gradient[base + i];
    }
}

// Discount each cash flow directly. Only rates up to its payment date contribute.
void bondReference(Scenarios& s, std::size_t row) {
    const auto base = row * n;
    double rate = 0.0, shock = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        rate += dt * s.x[base + i];
        shock += dt * s.direction[base + i];
        const double cash = payment(i) * std::exp(-rate);
        s.values[row] += cash;
        for (std::size_t j = 0; j <= i; ++j) {
            s.gradient[base + j] -= dt * cash;
            s.product[base + j] += dt * cash * shock;
        }
    }
}

void check(const Buffer& actual, const Buffer& expected, const std::string& label) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!(std::abs(actual.at(i) - expected[i]) <= 1e-12 * (1.0 + std::abs(expected[i]))))
            throw std::runtime_error(label + " mismatch at element " + std::to_string(i));
}

void benchmark(bool bond, bool smoke) {
    const std::size_t rows = smoke ? 67 : 2051;
    const std::size_t samples = smoke ? 1 : 7;
    const auto f = bond ? couponBond() : trackingVariance();
    Scenarios s(rows);
    std::mt19937 engine(821);
    auto noise = [&] { return static_cast<double>(engine() % 20001) * 0.0001 - 1.0; };
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t i = 0; i < n; ++i) {
            const double level = 0.02 + 0.001 * static_cast<double>(i);
            s.x[row * n + i] = bond ? level + 0.01 * noise() : target + 0.02 * noise();
            s.direction[row * n + i] = (bond ? 0.001 : 0.005) * noise();
        }
        if (bond) bondReference(s, row);
        else varianceReference(s, row);
    }

    std::cout << (bond ? "Coupon bond" : "Tracking variance") << ", rows " << rows
              << ", inputs " << n << ", nodes " << f.nodeCount() << ", samples " << samples
              << "\nRunner                     Lanes  Workers   Code bytes   Scratch bytes    ns/row   Checksum\n";
    Buffer values(rows), gradient(rows * n), product(rows * n), times(samples);
    auto measure = [&](const af::HvpAccelerator& a, const std::string& prefix,
                       std::size_t workers, auto evaluate) {
        const auto label = prefix + af::backendName(a.backend()) +
            (a.compiledHvp() ? " HVP JIT" : a.compiled() ? " first JIT" : " interpreted");
        double checksum = 0.0;
        for (std::size_t i = 0; i <= samples; ++i) {
            for (auto* buffer : {&values, &gradient, &product})
                std::fill(buffer->begin(), buffer->end(), std::numeric_limits<double>::quiet_NaN());
            const auto start = std::chrono::steady_clock::now();
            evaluate();
            const std::chrono::duration<double, std::nano> elapsed =
                std::chrono::steady_clock::now() - start;
            check(values, s.values, label + " value");
            check(gradient, s.gradient, label + " gradient");
            check(product, s.product, label + " HVP");
            if (i == 0) continue; // Warm-up.
            const auto k = i - 1;
            times[k] = elapsed.count() / static_cast<double>(rows);
            checksum += values[k] + gradient[k * n + k] + product[k * n + k];
        }
        std::sort(times.begin(), times.end());
        std::cout << std::left << std::setw(26) << label << std::right << std::setw(6) << a.width()
                  << std::setw(9) << workers << std::setw(13) << a.codeBytes()
                  << std::setw(16) << workers * a.workspaceBytes()
                  << std::fixed << std::setprecision(2) << std::setw(10) << times[samples / 2]
                  << "   " << std::setprecision(10) << checksum << '\n';
    };

    for (auto backend : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        const std::string name = af::backendName(backend);
        if (!af::isAvailable(backend)) {
            std::cout << name << " skipped (backend unavailable)\n";
            continue;
        }
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            if (backend == af::Backend::scalar && mode == af::Compilation::jit) continue;
            const af::HvpAccelerator a(f, backend, mode);
            if (a.backend() != backend) throw std::runtime_error("Unexpected backend fallback");
            if (mode == af::Compilation::jit && !a.compiled()) {
                std::cout << name << " JIT skipped (no native code generated)\n";
                continue;
            }
            auto w = a.createWorkspace();
            measure(a, "", 1, [&] { a.evaluate(w, s.x, s.direction, rows, values, gradient, product); });
        }
    }

    const af::HvpAccelerator automatic(f, af::Backend::automatic, af::Compilation::jit);
    for (std::size_t workers : {1u, 4u}) {
        af::ParallelHvpEvaluator pool(automatic, workers, smoke ? 1u : 256u);
        measure(automatic, "pool ", workers, [&] {
            pool.evaluate(s.x, s.direction, rows, values, gradient, product);
        });
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_hvp_benchmark [--smoke]\n";
        return 2;
    }
    for (bool bond : {false, true}) benchmark(bond, smoke);
}
