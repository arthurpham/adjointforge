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
constexpr std::size_t steps = 31, outputs = 2 * steps + 1;
constexpr double face = 100.0, bp = 0.0001;

// Two semiannual periods followed by 29 annual periods.
double dt(std::size_t i) { return i < 2 ? 0.5 : 1.0; }
double coupon(std::size_t i) { return 0.015 + 0.001 * static_cast<double>(i); }

af::Function record() {
    af::Recorder r;
    af::Scalar discount = 1.0, annuity = 0.0;
    std::vector<af::Scalar> prices;
    prices.reserve(outputs);
    for (std::size_t i = 0; i < steps; ++i) {
        discount *= exp(-dt(i) * r.input());
        annuity += dt(i) * discount;
        prices.push_back(face * discount);
        prices.push_back(face * (discount + coupon(i) * annuity));
    }
    prices.push_back((1.0 - discount) / annuity);
    return r.finalize(prices);
}

struct Scenarios {
    Buffer rates, shocks, values, tangents;
    explicit Scenarios(std::size_t rows) : rates(rows * steps), shocks(rows * steps),
                                           values(rows * outputs), tangents(rows * outputs) {}
};

// Discount each payment from the integrated curve. A payment's derivative
// is minus its present value times its cumulative rate shock.
void reference(Scenarios& s, std::size_t row) {
    const auto offset = row * outputs;
    std::array<double, steps> discount{}, shock{};
    double rate = 0.0, shift = 0.0;
    for (std::size_t i = 0; i < steps; ++i) {
        rate += dt(i) * s.rates[row * steps + i];
        shift += dt(i) * s.shocks[row * steps + i];
        discount[i] = std::exp(-rate);
        shock[i] = shift;
        const auto k = offset + 2 * i;
        s.values[k] = face * discount[i];
        s.tangents[k] = -s.values[k] * shift;
        for (std::size_t j = 0; j <= i; ++j) {
            const double payment = face * (coupon(i) * dt(j) + (i == j ? 1.0 : 0.0));
            const double pv = payment * discount[j];
            s.values[k+1] += pv;
            s.tangents[k+1] -= pv * shock[j];
        }
    }

    // Differentiate the par identity D_last + par * sum(dt * D) = 1.
    double annuity = 0.0, weighted = 0.0;
    for (std::size_t i = 0; i < steps; ++i) {
        annuity += dt(i) * discount[i];
        weighted += dt(i) * discount[i] * shock[i];
    }
    const double par = (1.0 - discount.back()) / annuity;
    s.values[offset + outputs - 1] = par;
    s.tangents[offset + outputs - 1] = (discount.back() * shock.back() + par * weighted) / annuity;
}

void check(const Buffer& actual, const Buffer& expected, const std::string& field) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!(std::abs(actual.at(i) - expected[i]) <= 1e-12 * (1.0 + std::abs(expected[i]))))
            throw std::runtime_error(field + " mismatch at row " + std::to_string(i / outputs) +
                                     ", output " + std::to_string(i % outputs));
}

void benchmark(std::size_t rows, std::size_t samples) {
    const auto f = record();
    Scenarios s(rows);
    std::mt19937 engine(479);
    auto noise = [&] { return static_cast<double>(engine() % 20001) * 0.0001 - 1.0; };
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t i = 0; i < steps; ++i) {
            const auto k = row * steps + i;
            const double t = static_cast<double>(i) / static_cast<double>(steps - 1);
            s.rates[k] = 0.005 + 0.04 * t + 0.01 * noise();
            switch (row % 5) {
            case 0: s.shocks[k] = bp; break;
            case 1: s.shocks[k] = bp * (2.0 * t - 1.0); break;
            case 2: s.shocks[k] = i == (row / 5) % steps ? -bp : 0.0; break;
            case 3: s.shocks[k] = 0.0; break;
            default: s.shocks[k] = 2.0 * bp * noise(); break;
            }
        }
        reference(s, row);
    }

    std::cout << "Bond strip, rows " << rows << ", inputs " << f.inputCount()
              << ", outputs " << f.outputCount() << ", nodes " << f.nodeCount() << ", samples " << samples
              << "\nRunner                     Lanes  Workers   Code bytes   Scratch bytes    ns/row   Checksum\n";
    Buffer values(rows * outputs), tangents(values.size()), times(samples);
    const auto measure = [&](const af::JvpAccelerator& plan, const std::string& label,
                             std::size_t workers, auto evaluate) {
        double checksum = 0.0;
        for (std::size_t i = 0; i <= samples; ++i) {
            for (auto* buf : {&values, &tangents})
                std::fill(buf->begin(), buf->end(), std::numeric_limits<double>::quiet_NaN());
            const auto start = std::chrono::steady_clock::now();
            evaluate();
            const std::chrono::duration<double, std::nano> elapsed = std::chrono::steady_clock::now() - start;
            check(values, s.values, label + " value");
            check(tangents, s.tangents, label + " JVP");
            if (!i) continue; // Warm-up.
            times[i-1] = elapsed.count() / static_cast<double>(rows);
            checksum += values[i * outputs + i] + tangents[i * outputs + outputs - 2] + values.back();
        }
        std::sort(times.begin(), times.end());
        std::cout << std::left << std::setw(26) << label << std::right << std::setw(6) << plan.width()
                  << std::setw(9) << workers << std::setw(13) << plan.codeBytes() << std::setw(16) << workers * plan.workspaceBytes()
                  << std::fixed << std::setprecision(2) << std::setw(10) << times[samples / 2]
                  << "   " << std::setprecision(10) << checksum << '\n';
    };
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        const std::string name = af::backendName(target);
        if (!af::isAvailable(target)) {
            std::cout << name << " skipped (backend unavailable)\n";
            continue;
        }
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            if (target == af::Backend::scalar && mode == af::Compilation::jit) continue;
            const af::JvpAccelerator plan(f, target, mode);
            if (plan.backend() != target) throw std::runtime_error("Unexpected backend fallback");
            if (mode == af::Compilation::jit && !plan.compiled()) {
                std::cout << name << " JIT skipped (no native code generated)\n";
                continue;
            }
            const auto label = name + (plan.compiledJvp() ? " JVP JIT" :
                                       plan.compiled() ? " forward JIT" : " interpreted");
            auto w = plan.createWorkspace();
            measure(plan, label, 1, [&] { plan.evaluate(w, s.rates, s.shocks, rows, values, tangents); });
        }
    }
    const af::JvpAccelerator automatic(f, af::Backend::automatic, af::Compilation::jit);
    const auto label = std::string("Pool ") + af::backendName(automatic.backend()) +
                       (automatic.compiledJvp() ? " JVP JIT" : automatic.compiled() ? " forward JIT" : " interpreted");
    for (std::size_t workers : {1u, 4u}) {
        af::ParallelJvpEvaluator pool(automatic, workers, rows < 256 ? 1 : 256);
        measure(automatic, label, workers, [&] { pool.evaluate(s.rates, s.shocks, rows, values, tangents); });
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_jvp_benchmark [--smoke]\n";
        return 2;
    }
    benchmark(smoke ? 67 : 2051, smoke ? 1 : 7);
}
