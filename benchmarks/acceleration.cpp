#include <adjointforge/acceleration.hpp>
#include <adjointforge/optimize.hpp>
#include "../examples/option_model.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr std::size_t rows = 1027; // Exercise the remainder on every vector backend.

template<class T>
T polynomial(T x, T y) {
    T p = x, q = y;
    for (int i = 0; i < 24; ++i) {
        p = x * p + y;
        q = y * q + x;
    }
    return p * q;
}

// Annual continuously compounded zero rates, including a short-end anchor.
constexpr std::size_t years = 30;
constexpr std::size_t buckets = years + 1;

af::Function recordCurve() {
    af::Recorder recorder;
    std::array<af::Scalar, buckets> rates;
    for (auto& rate : rates) rate = recorder.input();
    af::Scalar pv = 0.0;
    for (std::size_t q = 1; q <= 4 * years; ++q) {
        const auto left = q / 4;
        const double weight = 0.25 * static_cast<double>(q % 4);
        auto rate = rates[left];
        if (weight != 0.0) rate += weight * (rates[left + 1] - rates[left]);
        const double cash = q == 4 * years ? 101.125 : 1.125;
        pv += cash * exp(-0.25 * static_cast<double>(q) * rate);
    }
    return recorder.finalize(pv);
}

template<class T>
T bond(T coupon, T rate) {
    const auto discount = 1.0 / (1.0 + rate);
    T pv = 100.0;
    for (int year = 0; year < 20; ++year) pv = (pv + coupon) * discount;
    return pv;
}

void check(const Buffer& actual, const Buffer& reference, const std::string& backend) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!(std::abs(actual[i] - reference[i]) <= 1e-11 * (1.0 + std::abs(reference[i])))) {
            std::cerr << backend << " mismatch at element " << i << " expected "
                      << reference[i] << " got " << actual[i] << '\n';
            throw std::runtime_error("Benchmark validation failed");
        }
    }
}

void benchmark(const char* label, const af::Function& f, const Buffer& inputs, std::size_t runs) {
    Buffer expected(rows * f.outputCount()), derivatives(rows * f.inputCount());
    Buffer values(expected.size()), gradients(derivatives.size());
    auto reference = f.createWorkspace();
    af::evaluateBatch(f, reference, inputs, rows, expected, &derivatives);
    std::cout << '\n' << label << " (" << f.nodeCount() << " nodes)\n"
              << "Backend / mode         Full B    Price B   Code bytes    Setup us   Forward ns   Forward+reverse ns    Checksum\n";

    auto measure = [&](const std::string& name, const auto& model, std::size_t bytes,
                       Clock::duration setup, auto evaluate) {
        const auto missing = std::numeric_limits<double>::quiet_NaN();
        std::fill(values.begin(), values.end(), missing);
        evaluate(nullptr);
        check(values, expected, name);
        std::fill(values.begin(), values.end(), missing);
        std::fill(gradients.begin(), gradients.end(), missing);
        evaluate(&gradients);
        check(values, expected, name);
        check(gradients, derivatives, name);

        double checksum = 0.0;
        auto time = [&](Buffer* gradient) {
            const auto start = Clock::now();
            for (std::size_t i = 0; i < runs; ++i) {
                evaluate(gradient);
                checksum += values[i % values.size()];
                if (gradient) checksum += gradients[i % gradients.size()];
            }
            const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
            return elapsed.count() / static_cast<double>(runs) / rows;
        };
        const auto forward = time(nullptr);
        const auto both = time(&gradients);
        std::cout << std::left << std::setw(19) << name << std::right
                  << std::setw(10) << model.workspaceBytes()
                  << std::setw(11) << model.workspaceBytes(af::WorkspaceMode::valuesOnly)
                  << std::setw(13) << bytes
                  << std::fixed << std::setprecision(2) << std::setw(12)
                  << std::chrono::duration<double, std::micro>(setup).count()
                  << std::setw(13) << forward << std::setw(21) << both
                  << "    " << std::setprecision(9) << checksum << '\n';
    };

    const auto start = Clock::now();
    auto workspace = f.createWorkspace();
    const auto scalarSetup = Clock::now() - start;
    auto pricesOnly = f.createWorkspace(af::WorkspaceMode::valuesOnly);
    measure("scalar", f, 0, scalarSetup, [&](Buffer* gradient) {
        af::evaluateBatch(f, gradient ? workspace : pricesOnly, inputs, rows, values, gradient);
    });
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        const std::string backend = af::backendName(target);
        if (!af::isAvailable(target)) {
            std::cout << backend << " skipped (backend unavailable)\n";
            continue;
        }
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            const auto begin = Clock::now();
            const af::Accelerator accelerator(f, target, mode);
            auto scratch = accelerator.createWorkspace();
            const auto setup = Clock::now() - begin;
            if (accelerator.backend() != target) throw std::runtime_error("Unexpected fallback");
            if (mode == af::Compilation::jit && !accelerator.compiled()) {
                std::cout << backend << " JIT skipped (no native code generated)\n";
                continue;
            }
            const auto name = backend + (accelerator.compiled() ? " JIT" : " interpreted");
            auto forwardOnly = accelerator.createWorkspace(af::WorkspaceMode::valuesOnly);
            measure(name, accelerator, accelerator.codeBytes(), setup, [&](Buffer* gradient) {
                accelerator.evaluate(gradient ? scratch : forwardOnly, inputs, rows, values, gradient);
            });
        }
    }
}

void curveBenchmark(std::size_t runs) {
    Buffer inputs(rows * buckets), prices(rows), risk(inputs.size());
    for (std::size_t i = 0; i < rows; ++i) {
        const double level = 0.06 * static_cast<double>(i) / (rows - 1) - 0.03;
        const double twist = 0.01 * std::sin(0.13 * static_cast<double>(i));
        auto* rates = inputs.data() + i * buckets;
        for (std::size_t k = 0; k < buckets; ++k) {
            const auto t = static_cast<double>(k);
            rates[k] = 0.038 - 0.016 * std::exp(-t / 8.0) + level + twist * (t / 15.0 - 1.0);
        }
        // Independent double reference. Split each cash flow's -time * PV
        // sensitivity between the two adjacent zero-rate buckets.
        for (std::size_t k = 0; k < years; ++k) {
            for (double w : {0.25, 0.5, 0.75, 1.0}) {
                const double t = static_cast<double>(k) + w;
                const double rate = (1.0 - w) * rates[k] + w * rates[k + 1];
                const double cash = t == years ? 101.125 : 1.125;
                const double pv = cash * std::exp(-t * rate);
                prices[i] += pv;
                risk[i * buckets + k] -= (1.0 - w) * t * pv;
                risk[i * buckets + k + 1] -= w * t * pv;
            }
        }
    }
    auto run = [&](const char* label, const af::Function& f) {
        auto scratch = f.createWorkspace();
        Buffer values(rows), gradient(inputs.size());
        af::evaluateBatch(f, scratch, inputs, rows, values, &gradient);
        check(values, prices, label);
        check(gradient, risk, label);
        benchmark(label, f, inputs, runs);
    };
    const auto original = recordCurve();
    run("30-year curve", original);
    const auto start = Clock::now();
    const auto reduced = af::optimize(original);
    const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
    std::cout << "\nGraph optimization took " << std::setprecision(2) << elapsed.count() << " us\n";
    run("30-year curve after optimization", reduced);
}
} // namespace

int main(int argc, char** argv) {
    const bool curve = argc > 1 && std::string_view(argv[1]) == "--curve";
    const int first = curve ? 2 : 1;
    std::size_t runs = curve ? 10 : 100;
    if (argc > first) {
        const std::string_view arg(argv[first]);
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, runs);
        if (argc != first + 1 || parsed.ec != std::errc{} || parsed.ptr != end || !runs) {
            std::cerr << "Usage: adjointforge_acceleration_benchmark [--curve] [positive-batch-count]\n";
            return 2;
        }
    }
    std::cout << rows << " scenarios per batch, " << runs << (runs == 1 ? " batch" : " batches")
              << " per timing, "
              << sizeof(void*) * 8 << "-bit\n";
    if (curve) {
        curveBenchmark(runs);
        return 0;
    }
    Buffer variables, bonds, markets;
    for (std::size_t i = 0; i < rows; ++i) {
        const double t = static_cast<double>(i) / rows;
        variables.insert(variables.end(), {0.15 + 0.76 * t, 0.85 - 0.75 * t});
        bonds.insert(bonds.end(), {2.0 + 4.0 * t, 0.1 * t - 0.01});
        markets.insert(markets.end(), {80 + 40 * t, 100, 0.3 - 0.2 * t, 0.07 * t - 0.02, 0.25 + 2 * t});
    }
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    benchmark("Polynomial", r.finalize(polynomial(x, y)), variables, runs);
    benchmark("Coupon bond", r.finalize(bond(x, y)), bonds, runs);
    benchmark("Black-Scholes", option::record(), markets, runs);
}
