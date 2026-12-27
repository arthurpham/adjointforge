#include <adjointforge/acceleration.hpp>
#include <algorithm>
#include <chrono>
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
constexpr std::size_t trades = 64;

// The risk report and reconciliation feed use opposite trade orderings.
af::Function portfolio() {
    af::Recorder r;
    af::Scalar total = 0.0;
    std::vector<af::Scalar> pnl;
    for (std::size_t k = 0; k < trades; ++k) {
        const auto units = r.input();
        pnl.push_back(units * r.input());
        total += pnl.back();
    }
    std::vector<af::Scalar> outputs{total};
    outputs.insert(outputs.end(), pnl.rbegin(), pnl.rend());
    outputs.insert(outputs.end(), pnl.begin(), pnl.end());
    return r.finalize(outputs);
}

void check(const Buffer& actual, const Buffer& expected, const std::string& label) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (actual.at(i) != expected[i])
            throw std::runtime_error(label + " mismatch at element " + std::to_string(i));
}

void benchmark(std::size_t rows, std::size_t samples) {
    const auto f = portfolio();
    Buffer inputs(rows * 2 * trades), risk(inputs.size()), report(rows * (1 + 2 * trades));
    // Bounded integer quantities and exact binary ticks give exact sums and partials.
    for (std::size_t row = 0; row < rows; ++row) {
        const auto base = row * (1 + 2 * trades);
        for (std::size_t k = 0; k < trades; ++k) {
            const auto i = 2 * (row * trades + k);
            const double units = static_cast<double>((71 * row + 37 * k) % 4093) - 2046.0;
            const double move = (static_cast<double>((19 * row + 53 * k) % 1021) - 510.0) / 64.0;
            inputs[i] = risk[i + 1] = units;
            inputs[i + 1] = risk[i] = move;
            report[base + trades - k] = report[base + trades + 1 + k] = units * move;
            report[base] += units * move;
        }
    }

    std::cout << "Portfolio P&L, rows " << rows << ", inputs " << f.inputCount()
              << ", outputs " << f.outputCount() << ", samples " << samples
              << "\nRunner                Values ns/row   M rows/s   Values+gradient ns/row   M rows/s   Checksum\n";
    Buffer values(report.size()), gradient(risk.size());
    auto measure = [&](const std::string& name, auto evaluate) {
        double checksum = 0.0;
        auto median = [&](Buffer* derivatives) {
            const auto missing = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), missing);
            if (derivatives) std::fill(gradient.begin(), gradient.end(), missing);
            evaluate(derivatives);
            check(values, report, name + " report");
            if (derivatives) check(gradient, risk, name + " gradient");

            Buffer times(samples);
            for (std::size_t i = 0; i < samples; ++i) {
                const auto start = std::chrono::steady_clock::now();
                evaluate(derivatives);
                const std::chrono::duration<double, std::nano> elapsed =
                    std::chrono::steady_clock::now() - start;
                times[i] = elapsed.count() / static_cast<double>(rows);
                checksum += values[i * f.outputCount() + i];
                if (derivatives) checksum += gradient[i * f.inputCount() + i];
            }
            std::sort(times.begin(), times.end());
            return times[samples / 2];
        };
        const double forward = median(nullptr);
        const double both = median(&gradient);
        std::cout << std::left << std::setw(21) << name << std::right << std::fixed
                  << std::setprecision(2) << std::setw(14) << forward << std::setw(11) << 1000.0 / forward
                  << std::setw(25) << both << std::setw(11) << 1000.0 / both
                  << "   " << std::setprecision(6) << checksum << '\n';
    };

    auto w = f.createWorkspace();
    measure("scalar", [&](Buffer* g) { af::evaluateBatch(f, w, inputs, rows, values, g); });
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
            measure(name + (a.compiled() ? " JIT" : " interpreted"),
                    [&](Buffer* g) { a.evaluate(scratch, inputs, rows, values, g); });
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_wide_benchmark [--smoke]\n";
        return 2;
    }
    benchmark(smoke ? 131 : 4099, smoke ? 1 : 7);
}
