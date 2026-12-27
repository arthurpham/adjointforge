#include <adjointforge/acceleration.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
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
constexpr std::size_t dates = 61;

// A 30-year bond pays quarterly in the first half year, then semiannually.
// Annual coupon 4%, face value 100, independently bumped zero rates.
double years(std::size_t k) { return k == 0 ? 0.25 : 0.5 * static_cast<double>(k); }
double cash(std::size_t k) { return (k < 2 ? 1.0 : 2.0) + (k + 1 == dates ? 100.0 : 0.0); }

af::Function record() {
    af::Recorder r;
    af::Scalar price = 0.0;
    for (std::size_t k = 0; k < dates; ++k)
        price += cash(k) * af::exp(-years(k) * r.input());
    return r.finalize(price);
}

struct Curves {
    Buffer rates, prices, gradients;
    explicit Curves(std::size_t rows) : rates(rows * dates), prices(rows), gradients(rates.size()) {
        std::mt19937 engine(877);
        auto draw = [&] { return static_cast<double>(engine() % 20001) * 0.0001 - 1.0; };
        for (std::size_t i = 0; i < rows; ++i) {
            const double level = 0.02 + 0.035 * draw();
            const double slope = 0.01 + 0.015 * draw();
            long double price = 0;
            for (std::size_t k = 0; k < dates; ++k) {
                const auto j = i * dates + k;
                rates[j] = i == 0 ? 0.0 : level + slope * (years(k) / 30.0) + 0.003 * draw();
                // Use two half-period discounts and the analytic rate partial.
                const long double t = years(k);
                const auto half = std::exp(-0.5L * t * rates[j]);
                const auto payment = cash(k) * half * half;
                price += payment;
                gradients[j] = static_cast<double>(-t * payment);
            }
            prices[i] = static_cast<double>(price);
        }
    }
};

// All reference prices and partials are nonzero for the chosen cash flows.
double check(const Buffer& actual, const Buffer& expected, const char* field) {
    double worst = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double error = std::abs((actual.at(i) - expected[i]) / expected[i]);
        if (!(error <= 1e-12))
            throw std::runtime_error(std::string(field) + " mismatch at element " + std::to_string(i));
        worst = (std::max)(worst, error);
    }
    return worst;
}

struct Runner {
    af::Accelerator plan;
    af::BatchWorkspace pricesOnly, reverse;
    Buffer values, gradients, priceTimes, gradientTimes;
    double priceError = 0.0, gradientError = 0.0, checksum = 0.0;

    Runner(const af::Function& f, af::Backend target, af::Compilation mode,
           af::MathMode math, std::size_t rows, std::size_t samples)
        : plan(f, target, mode, math),
          pricesOnly(plan.createWorkspace(af::WorkspaceMode::valuesOnly)),
          reverse(plan.createWorkspace()), values(rows), gradients(rows * dates),
          priceTimes(samples), gradientTimes(samples) {
        if (plan.backend() != target) throw std::runtime_error("Unexpected backend fallback");
    }

    void sample(const Curves& curves, std::size_t pass) {
        const auto rows = values.size();
        const double missing = std::numeric_limits<double>::quiet_NaN();
        for (bool risk : {false, true}) {
            std::fill(values.begin(), values.end(), missing);
            if (risk) std::fill(gradients.begin(), gradients.end(), missing);
            const auto start = std::chrono::steady_clock::now();
            if (risk) plan.evaluate(reverse, curves.rates, rows, values, &gradients);
            else plan.evaluate(pricesOnly, curves.rates, rows, values);
            const std::chrono::duration<double, std::nano> elapsed =
                std::chrono::steady_clock::now() - start;
            priceError = (std::max)(priceError, check(values, curves.prices, "Price"));
            if (risk) gradientError = (std::max)(gradientError, check(gradients, curves.gradients, "Gradient"));
            if (!pass) continue; // Warm-up.
            auto& times = risk ? gradientTimes : priceTimes;
            times[pass - 1] = elapsed.count() / static_cast<double>(rows);
            checksum += values[pass] + (risk ? gradients[pass * dates + dates - 1] : 0.0);
        }
    }

    void report(const char* math) {
        auto median = [](Buffer& times) {
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };
        std::cout << std::left << std::setw(10) << af::backendName(plan.backend())
                  << std::setw(13) << (plan.compiled() ? "JIT" : "interpreted")
                  << std::setw(11) << math << std::right << std::setw(6) << plan.width()
                  << std::fixed << std::setprecision(2) << std::setw(13) << median(priceTimes)
                  << std::setw(15) << median(gradientTimes) << std::scientific
                  << std::setw(13) << priceError << std::setw(13) << gradientError
                  << std::fixed << std::setprecision(8) << "   " << checksum << '\n';
    }
};

void benchmark(std::size_t rows, std::size_t samples) {
    const auto f = record();
    const Curves curves(rows);
    std::cout << "Discounted bond, rows " << rows << ", rates " << dates << ", nodes "
              << f.nodeCount() << ", samples " << samples << '\n'
              << "Backend   Compilation  Math       Lanes     Price ns    Price+g ns    Price err     Grad err   Checksum\n";
    Runner scalar(f, af::Backend::scalar, af::Compilation::interpret, af::MathMode::standard, rows, samples);
    for (std::size_t pass = 0; pass <= samples; ++pass) scalar.sample(curves, pass);
    scalar.report("standard");

    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) {
            std::cout << af::backendName(target) << " skipped (backend unavailable)\n";
            continue;
        }
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            Runner standard(f, target, mode, af::MathMode::standard, rows, samples);
            Runner packed(f, target, mode, af::MathMode::vectorExp, rows, samples);
            if (mode == af::Compilation::jit && (!standard.plan.compiled() || !packed.plan.compiled())) {
                std::cout << af::backendName(target) << " JIT pair skipped (native code unavailable)\n";
                continue;
            }
            // Alternate order so neither math mode always runs second.
            for (std::size_t pass = 0; pass <= samples; ++pass) {
                auto& first = pass % 2 ? standard : packed;
                auto& second = pass % 2 ? packed : standard;
                first.sample(curves, pass);
                second.sample(curves, pass);
            }
            standard.report("standard");
            packed.report("vectorExp");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_vector_exp_benchmark [--smoke]\n";
        return 2;
    }
    benchmark(smoke ? 67 : 2051, smoke ? 1 : 7);
}
