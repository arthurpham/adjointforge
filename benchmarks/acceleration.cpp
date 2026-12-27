#include <adjointforge/acceleration.hpp>
#include "../examples/option_model.hpp"
#include <algorithm>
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
              << "Backend / mode      Code bytes    Setup us   Forward ns   Forward+reverse ns    Checksum\n";

    auto measure = [&](const std::string& name, std::size_t bytes, Clock::duration setup, auto evaluate) {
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
        std::cout << std::left << std::setw(19) << name << std::right << std::setw(11) << bytes
                  << std::fixed << std::setprecision(2) << std::setw(12)
                  << std::chrono::duration<double, std::micro>(setup).count()
                  << std::setw(13) << forward << std::setw(21) << both
                  << "    " << std::setprecision(9) << checksum << '\n';
    };

    const auto start = Clock::now();
    auto workspace = f.createWorkspace();
    const auto scalarSetup = Clock::now() - start;
    measure("scalar", 0, scalarSetup, [&](Buffer* gradient) {
        af::evaluateBatch(f, workspace, inputs, rows, values, gradient);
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
            measure(name, accelerator.codeBytes(), setup, [&](Buffer* gradient) {
                accelerator.evaluate(scratch, inputs, rows, values, gradient);
            });
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    std::size_t runs = 100;
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, runs);
        if (argc != 2 || parsed.ec != std::errc{} || parsed.ptr != end || !runs) {
            std::cerr << "Usage: adjointforge_acceleration_benchmark [positive-batch-count]\n";
            return 2;
        }
    }
    std::cout << rows << " scenarios per batch, " << runs << (runs == 1 ? " batch" : " batches")
              << " per timing, "
              << sizeof(void*) * 8 << "-bit\n";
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
