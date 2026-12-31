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
constexpr std::size_t tenors = 17;

double years(std::size_t k) { return 0.5 + 0.25 * static_cast<double>(k % tenors); }
double strike(std::size_t k) { return 80.0 + 2.5 * static_cast<double>(k % tenors); }
double notional(std::size_t k) { return 100.0 + 5.0 * static_cast<double>(k % tenors); }

// Each option pays notional * max(log(terminal spot / strike), 0).
af::Function record(std::size_t trades) {
    af::Recorder r;
    af::Scalar price = 0.0;
    for (std::size_t k = 0; k < trades; ++k) {
        const auto spot = r.input();
        const auto vol = r.input();
        const auto rate = r.input();
        const double t = years(k);
        const auto growth = t * af::log1p(rate);
        const auto discount = af::exp(-growth);
        const auto width = std::sqrt(t) * vol;
        const auto mean = af::log(spot / strike(k)) + growth - 0.5 * width * width;
        const auto z = mean / width;
        price += notional(k) * discount * (mean * af::normal_cdf(z) + width * af::normal_pdf(z));
    }
    return r.finalize(price);
}

struct Markets {
    const std::size_t inputs;
    Buffer levels, prices, gradients;
    Markets(std::size_t rows, std::size_t trades)
        : inputs(3 * trades), levels(rows * inputs), prices(rows), gradients(levels.size()) {
        std::mt19937 engine(877);
        auto draw = [&] { return static_cast<double>(engine() % 20001) * 0.0001 - 1.0; };
        const auto densityScale = 1.0L / std::sqrt(2.0L * std::acos(-1.0L));
        for (std::size_t i = 0; i < rows; ++i) {
            long double price = 0;
            for (std::size_t k = 0; k < trades; ++k) {
                const auto j = i * inputs + 3 * k;
                levels[j] = strike(k) * (i == 0 ? 1.0 : 1.0 + 0.25 * draw());
                levels[j + 1] = 0.26 + 0.14 * draw();
                levels[j + 2] = i == 0 ? 0.0 : 0.02 + 0.035 * draw();

                // Separate scalar reference using a power discount and closed-form partials.
                const long double spot = levels[j], vol = levels[j + 1], rate = levels[j + 2];
                const long double t = years(k), exercise = strike(k);
                const auto discount = std::pow(1.0L + rate, -t);
                const auto root = std::sqrt(t);
                const auto w = vol * root;
                const auto m = std::log(spot) - std::log(exercise) - std::log(discount) - 0.5L * w * w;
                const auto z = m / w;
                const auto cdf = 0.5L * std::erfc(-z / std::sqrt(2.0L));
                const auto pdf = densityScale * std::exp(-0.5L * z * z);
                const auto q = w * (pdf + z * cdf);
                const auto scale = notional(k) * discount;
                price += scale * q;
                // dq = cdf * dm + pdf * dw, since the two dz terms cancel.
                gradients[j] = static_cast<double>(scale * cdf / spot);
                gradients[j + 1] = static_cast<double>(scale * root * (pdf - w * cdf));
                gradients[j + 2] = static_cast<double>(scale * t * (cdf - q) / (1.0L + rate));
            }
            prices[i] = static_cast<double>(price);
        }
    }
};

double check(const Buffer& actual, const Buffer& expected, const char* field) {
    double worst = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double error = std::abs(actual.at(i) - expected[i]) / (1.0 + std::abs(expected[i]));
        if (!(error <= 2e-11))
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
          reverse(plan.createWorkspace()), values(rows), gradients(rows * f.inputCount()),
          priceTimes(samples), gradientTimes(samples) {
        if (plan.backend() != target) throw std::runtime_error("Unexpected backend fallback");
    }

    void sample(const Markets& markets, std::size_t pass) {
        const auto rows = values.size();
        const double missing = std::numeric_limits<double>::quiet_NaN();
        for (bool risk : {false, true}) {
            std::fill(values.begin(), values.end(), missing);
            if (risk) std::fill(gradients.begin(), gradients.end(), missing);
            const auto start = std::chrono::steady_clock::now();
            if (risk) plan.evaluate(reverse, markets.levels, rows, values, &gradients);
            else plan.evaluate(pricesOnly, markets.levels, rows, values);
            const std::chrono::duration<double, std::nano> elapsed =
                std::chrono::steady_clock::now() - start;
            priceError = (std::max)(priceError, check(values, markets.prices, "Price"));
            if (risk) gradientError = (std::max)(gradientError, check(gradients, markets.gradients, "Gradient"));
            if (!pass) continue; // Warm-up.
            auto& times = risk ? gradientTimes : priceTimes;
            times[pass - 1] = elapsed.count() / static_cast<double>(rows);
            checksum += values[pass] + (risk ? gradients[(pass + 1) * markets.inputs - 1] : 0.0);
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

void benchmark(std::size_t rows, std::size_t samples, std::size_t trades) {
    const auto f = record(trades);
    const Markets markets(rows, trades);
    std::cout << "Log-return options, rows " << rows << ", inputs " << markets.inputs << ", nodes "
              << f.nodeCount() << ", samples " << samples << '\n'
              << "Backend   Compilation  Math       Lanes     Price ns    Price+g ns    Price err     Grad err   Checksum\n";
    Runner scalar(f, af::Backend::scalar, af::Compilation::interpret, af::MathMode::standard, rows, samples);
    for (std::size_t pass = 0; pass <= samples; ++pass) scalar.sample(markets, pass);
    scalar.report("standard");

    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) {
            std::cout << af::backendName(target) << " skipped (backend unavailable)\n";
            continue;
        }
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            Runner standard(f, target, mode, af::MathMode::standard, rows, samples);
            Runner packed(f, target, mode, af::MathMode::vectorMath, rows, samples);
            if (mode == af::Compilation::jit && (!standard.plan.compiled() || !packed.plan.compiled())) {
                std::cout << af::backendName(target) << " JIT pair skipped (native code unavailable)\n";
                continue;
            }
            // Alternate order so neither math mode always runs second.
            for (std::size_t pass = 0; pass <= samples; ++pass) {
                auto& first = pass % 2 ? standard : packed;
                auto& second = pass % 2 ? packed : standard;
                first.sample(markets, pass);
                second.sample(markets, pass);
            }
            standard.report("standard");
            packed.report("vectorMath");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool wide = argc > 1 && std::string_view(argv[1]) == "--wide";
    const int next = wide ? 2 : 1;
    const bool smoke = argc == next + 1 && std::string_view(argv[next]) == "--smoke";
    if (argc != next && !smoke) {
        std::cerr << "Usage: adjointforge_vector_math_benchmark [--wide] [--smoke]\n";
        return 2;
    }
    const auto rows = wide ? (smoke ? 19u : 211u) : (smoke ? 67u : 2051u);
    benchmark(rows, smoke ? 1 : 7, wide ? 10 * tenors : tenors);
}
