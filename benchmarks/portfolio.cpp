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
constexpr std::size_t bonds = 12;
constexpr std::size_t years = 2 * bonds;

double coupon(std::size_t j) { return 2.0 + 0.25 * static_cast<double>(j); }

af::Function portfolio() {
    af::Recorder r;
    af::Scalar annuity = 0.0;
    std::vector<af::Scalar> prices;
    for (std::size_t t = 1; t <= years; ++t) {
        const auto discount = exp(-static_cast<double>(t) * r.input());
        annuity += discount;
        if (t % 2 == 0)
            prices.push_back(coupon(prices.size()) * annuity + 100.0 * discount);
    }
    return r.finalize(prices);
}

struct Scenarios {
    Buffer rates, positions, prices, risk;

    explicit Scenarios(std::size_t rows) : rates(rows * years), positions(rows * bonds),
                                          prices(rows * bonds), risk(rows * years) {
        for (std::size_t i = 0; i < rows; ++i) {
            const double level = 0.06 * static_cast<double>(i) / static_cast<double>(rows - 1) - 0.01;
            for (std::size_t k = 0; k < years; ++k)
                rates[i * years + k] = level + 0.001 * static_cast<double>(k);

            // Independent cash-flow reference. Each payment at t contributes
            // -t * discounted payment to its zero-rate bucket.
            for (std::size_t j = 0; j < bonds; ++j) {
                const auto maturity = 2 * (j + 1);
                const auto index = i * bonds + j;
                const double amount = 1.0 + static_cast<double>((i + 3 * j) % 7);
                positions[index] = j % 2 ? -amount : amount;
                for (std::size_t t = 1; t <= maturity; ++t) {
                    const auto bucket = i * years + t - 1;
                    const double time = static_cast<double>(t);
                    const double cash = coupon(j) + (t == maturity ? 100.0 : 0.0);
                    const double pv = cash * std::exp(-time * rates[bucket]);
                    prices[index] += pv;
                    risk[bucket] -= positions[index] * time * pv;
                }
            }
        }
    }
};

void check(const Buffer& actual, const Buffer& expected, const std::string& label) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!(std::abs(actual.at(i) - expected[i]) <= 1e-10 * (1.0 + std::abs(expected[i]))))
            throw std::runtime_error(label + " mismatch at element " + std::to_string(i));
}

void benchmark(std::size_t rows, std::size_t samples) {
    const auto f = portfolio();
    const Scenarios s(rows);
    Buffer values(rows * bonds), gradients(rows * years), partials(rows * years);
    std::cout << rows << " scenarios, " << samples << (samples == 1 ? " sample, " : " samples, ")
              << f.nodeCount() << " nodes\n"
              << "Runner                        Separate ns/row    VJP ns/row    Speedup    Checksum\n";

    auto report = [&](const std::string& name, auto separate, auto vjp) {
        double checksum = 0.0;
        auto measure = [&](auto work, const std::string& label) {
            const auto missing = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), missing);
            std::fill(gradients.begin(), gradients.end(), missing);
            work();
            check(values, s.prices, label + " price");
            check(gradients, s.risk, label + " sensitivity");
            Buffer timings(samples);
            for (std::size_t i = 0; i < samples; ++i) {
                const auto start = Clock::now();
                work();
                const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
                timings[i] = elapsed.count() / static_cast<double>(rows);
                checksum += values[i] + gradients[i];
            }
            std::sort(timings.begin(), timings.end());
            return timings[samples / 2];
        };
        const double many = measure(separate, name + " separate");
        const double one = measure(vjp, name + " VJP");
        std::cout << std::left << std::setw(27) << name << std::right << std::fixed
                  << std::setprecision(2) << std::setw(18) << many << std::setw(14) << one
                  << std::setw(10) << many / one << "x    " << std::setprecision(8) << checksum << '\n';
    };

    // Scalar baseline reuses the forward values for all twelve reverse sweeps.
    auto w = f.createWorkspace();
    report("scalar", [&] {
        std::fill(gradients.begin(), gradients.end(), 0.0);
        for (std::size_t i = 0; i < rows; ++i) {
            w.setInputs(s.rates.data() + i * years, years);
            f.forward(w);
            for (std::size_t j = 0; j < bonds; ++j) {
                const auto index = i * bonds + j;
                values[index] = w.value(j);
                f.reverse(w, j);
                for (std::size_t k = 0; k < years; ++k)
                    gradients[i * years + k] += s.positions[index] * w.gradient(k);
            }
        }
    }, [&] { af::evaluateBatchVjp(f, w, s.rates, rows, values, s.positions, gradients); });

    // Each single-output batch call includes its own forward pass.
    auto batch = [&](const std::string& label, auto single, auto vjp) {
        report(label, [&] {
            std::fill(gradients.begin(), gradients.end(), 0.0);
            for (std::size_t j = 0; j < bonds; ++j) {
                single(j);
                for (std::size_t i = 0; i < rows; ++i) {
                    const double weight = s.positions[i * bonds + j];
                    for (std::size_t k = 0; k < years; ++k)
                        gradients[i * years + k] += weight * partials[i * years + k];
                }
            }
        }, vjp);
    };

    for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
        const af::Accelerator a(f, af::Backend::automatic, mode);
        if (mode == af::Compilation::jit && !a.compiled()) {
            std::cout << "JIT skipped (no native code generated)\n";
            continue;
        }
        const std::string name = std::string(af::backendName(a.backend())) +
                                 (a.compiled() ? " JIT" : " interpreted");
        auto scratch = a.createWorkspace();
        batch(name, [&](std::size_t j) { a.evaluate(scratch, s.rates, rows, values, &partials, j); },
              [&] { a.evaluateVjp(scratch, s.rates, rows, values, s.positions, gradients); });
        af::ParallelEvaluator pool(a, 4);
        batch(name + " x4", [&](std::size_t j) { pool.evaluate(s.rates, rows, values, &partials, j); },
              [&] { pool.evaluateVjp(s.rates, rows, values, s.positions, gradients); });
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_portfolio_benchmark [--smoke]\n";
        return 2;
    }
    benchmark(smoke ? 1027 : 4099, smoke ? 1 : 5);
}
