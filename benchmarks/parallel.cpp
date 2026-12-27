#include <adjointforge/parallel.hpp>
#include <adjointforge/batch.hpp>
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
using Clock = std::chrono::steady_clock;
constexpr std::size_t years = 20;

// A coupon amount and one effective forward rate for each future year.
af::Function bond() {
    af::Recorder r;
    auto coupon = r.input();
    af::Scalar discount = 1.0, income = 0.0;
    for (std::size_t i = 0; i < years; ++i) {
        discount /= 1.0 + r.input();
        income += coupon * discount;
    }
    const auto principal = 100.0 * discount;
    return r.finalize({income + principal, principal});
}

Buffer scenarios(std::size_t rows) {
    Buffer inputs;
    inputs.reserve(rows * (years + 1));
    for (std::size_t i = 0; i < rows; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(rows - 1);
        inputs.push_back(2.0 + 4.0 * t);
        const double level = 0.06 * t - 0.01;
        const double slope = 0.015 + 0.02 * std::sin(20.0 * t);
        for (std::size_t k = 0; k < years; ++k)
            inputs.push_back(level + slope * static_cast<double>(k) / (years - 1));
    }
    return inputs;
}

void check(const Buffer& actual, const Buffer& expected, const std::string& runner) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!(std::abs(actual.at(i) - expected[i]) <= 1e-11 * (1.0 + std::abs(expected[i]))))
            throw std::runtime_error(runner + " mismatch at element " + std::to_string(i));
    }
}

void benchmark(const af::Function& f, std::size_t rows, std::size_t repeats, std::size_t samples) {
    const auto inputs = scenarios(rows);
    Buffer values(rows * f.outputCount()), gradients(inputs.size());
    Buffer expected(values.size());
    std::vector<Buffer> reference(f.outputCount(), Buffer(gradients.size()));
    auto w = f.createWorkspace();
    for (std::size_t k = 0; k < f.outputCount(); ++k)
        af::evaluateBatch(f, w, inputs, rows, expected, &reference[k], k);

    for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
        const af::Accelerator a(f, af::Backend::automatic, mode);
        if (mode == af::Compilation::jit && !a.compiled()) {
            std::cout << "JIT skipped (no native code generated)\n";
            continue;
        }
        std::cout << '\n' << af::backendName(a.backend()) << (a.compiled() ? " JIT" : " interpreted")
                  << ", rows " << rows << ", batches/sample " << repeats << ", samples " << samples
                  << "\nRunner        Value ns/row    Speedup    Value+gradient ns/row    Speedup    Checksum\n";
        double serialValue = 0, serialRisk = 0;
        auto measure = [&](const std::string& runner, auto evaluate) {
            // Validate every field, including the second output's sensitivities.
            const double unset = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), unset);
            evaluate(nullptr, 0);
            check(values, expected, runner);
            for (std::size_t k = 0; k < f.outputCount(); ++k) {
                std::fill(values.begin(), values.end(), unset);
                std::fill(gradients.begin(), gradients.end(), unset);
                evaluate(&gradients, k);
                check(values, expected, runner);
                check(gradients, reference[k], runner);
            }
            double checksum = 0;
            auto median = [&](Buffer* risk) {
                Buffer timings(samples);
                for (auto& sample : timings) {
                    const auto start = Clock::now();
                    for (std::size_t i = 0; i < repeats; ++i) {
                        evaluate(risk, 0);
                        checksum += values[i % values.size()];
                        if (risk) checksum += gradients[i % gradients.size()];
                    }
                    const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
                    sample = elapsed.count() / static_cast<double>(repeats * rows);
                }
                std::sort(timings.begin(), timings.end());
                return timings[samples / 2];
            };
            const double value = median(nullptr);
            const double risk = median(&gradients);
            if (value <= 0 || risk <= 0) throw std::runtime_error("Timer resolution too low");
            if (serialValue == 0) {
                serialValue = value;
                serialRisk = risk;
            }
            std::cout << std::left << std::setw(11) << runner << std::right << std::fixed
                      << std::setprecision(2) << std::setw(15) << value
                      << std::setw(10) << serialValue / value << 'x' << std::setw(25) << risk
                      << std::setw(10) << serialRisk / risk << "x    "
                      << std::setprecision(8) << checksum << '\n';
        };

        auto scratch = a.createWorkspace();
        measure("serial", [&](Buffer* risk, std::size_t k) {
            a.evaluate(scratch, inputs, rows, values, risk, k);
        });
        {
            af::ParallelEvaluator pool(a, 4);
            measure("default 4", [&](Buffer* risk, std::size_t k) {
                pool.evaluate(inputs, rows, values, risk, k);
            });
        }
        for (std::size_t count : {1u, 2u, 4u, 8u}) {
            // Request the full concurrency even on short batches to expose
            // dispatch overhead. The default pool limits tiny requests.
            af::ParallelEvaluator pool(a, count, af::WorkspaceMode::valuesAndGradients, 1);
            if (pool.workers() != count) throw std::runtime_error("Unexpected worker count");
            measure("workers " + std::to_string(count), [&](Buffer* risk, std::size_t k) {
                pool.evaluate(inputs, rows, values, risk, k);
            });
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_parallel_benchmark [--smoke]\n";
        return 2;
    }
    const auto f = bond();
    std::cout << "20-year coupon bond, " << f.inputCount() << " inputs, "
              << f.nodeCount() << " nodes, " << sizeof(void*) * 8 << "-bit\n";
    benchmark(f, 67, smoke ? 1 : 32, smoke ? 1 : 5);
    benchmark(f, smoke ? 1027 : 16387, 1, smoke ? 1 : 5);
}
