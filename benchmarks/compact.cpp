#include <adjointforge/adjointforge.hpp>
#include <adjointforge/compact.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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
constexpr double dt = 1.0 / 365.0;

// Term insurance with a unit death benefit and a linearly rising mortality hazard.
af::Function policy(std::size_t days) {
    af::Recorder r;
    const auto initial = r.input();
    const auto slope = r.input();
    const auto rate = r.input();
    const auto premium = r.input();
    const auto step = exp(-dt * rate);
    af::Scalar alive = 1.0, discount = 1.0, claims, annuity, halfway;
    for (std::size_t day = 0; day < days; ++day) {
        const double midpoint = (static_cast<double>(day) + 0.5) * dt;
        const auto hazard = initial + slope * midpoint;
        const auto deaths = alive * (-expm1(-dt * hazard));
        alive -= deaths;
        discount *= step;
        claims += discount * deaths;
        annuity += discount * alive;
        if (day + 1 == days / 2) halfway = alive;
    }
    const auto premiums = premium * dt * annuity;
    return r.finalize({premiums, claims, premiums - claims, halfway, alive});
}

// Integrate the hazard directly, then discount each end-of-day cash flow.
Buffer reference(const Buffer& x, std::size_t days) {
    double previous = 1.0, premiums = 0.0, claims = 0.0, halfway = 0.0;
    for (std::size_t day = 1; day <= days; ++day) {
        const double t = static_cast<double>(day) / 365.0;
        const double survival = std::exp(-x[0] * t - 0.5 * x[1] * t * t);
        const double discount = std::exp(-x[2] * t);
        premiums += discount * survival * x[3] / 365.0;
        claims += discount * (previous - survival);
        if (day == days / 2) halfway = survival;
        previous = survival;
    }
    return {premiums, claims, premiums - claims, halfway, previous};
}

void storage(const af::Function& f, const af::ValuePlan& plan) {
    const auto full = f.workspaceBytes(af::WorkspaceMode::valuesOnly);
    const auto compact = plan.workspaceBytes();
    const auto mapping = plan.mappingBytes();
    std::cout << "Nodes " << f.nodeCount() << ", outputs " << f.outputCount()
              << ", compact slots " << compact / sizeof(double)
              << "\nScratch bytes per worker, ordinary " << full << ", compact " << compact
              << "\nShared slot map bytes " << mapping
              << "\nWorkers    Ordinary bytes    Compact bytes including map\n";
    for (std::uint64_t workers : {1u, 4u, 16u})
        std::cout << std::setw(7) << workers << std::setw(18) << workers * full
                  << std::setw(31) << mapping + workers * compact << '\n';
    if (full > compact)
        std::cout << "First worker count with lower total bytes " << 1 + mapping / (full - compact) << '\n';
}

struct Scenario {
    Buffer input, expected;
};

template<class Evaluate>
void measure(const std::string& name, const std::vector<Scenario>& scenarios,
             std::size_t samples, Evaluate evaluate) {
    Buffer output(scenarios.front().expected.size()), times(samples);
    for (const auto& s : scenarios) {
        std::fill(output.begin(), output.end(), std::numeric_limits<double>::quiet_NaN());
        evaluate(s.input, output);
        for (std::size_t i = 0; i < output.size(); ++i)
            if (!(std::abs(output[i] - s.expected[i]) <= 1e-11 * (1.0 + std::abs(s.expected[i]))))
                throw std::runtime_error(name + " mismatch at output " + std::to_string(i));
    }

    double checksum = 0.0;
    for (auto& time : times) {
        const auto start = Clock::now();
        for (const auto& s : scenarios) {
            evaluate(s.input, output);
            for (double value : output) checksum += value;
        }
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        time = elapsed.count() / static_cast<double>(scenarios.size());
    }
    std::sort(times.begin(), times.end());
    std::cout << name << "   " << std::fixed << std::setprecision(2) << times[samples / 2]
              << " us/scenario   checksum " << std::setprecision(10) << checksum << '\n';
}

void benchmark(bool smoke) {
    const std::size_t days = smoke ? 365 : 30 * 365;
    const std::size_t count = smoke ? 2 : 8;
    const std::size_t samples = smoke ? 1 : 7;
    std::vector<Scenario> scenarios;
    for (std::size_t i = 0; i < count; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(count - 1);
        Buffer x{0.001 + 0.004 * t, 0.0001 + 0.0002 * t, -0.01 + 0.06 * t, 0.003 + 0.002 * t};
        scenarios.push_back({x, reference(x, days)});
    }
    const auto f = policy(days);
    const auto start = Clock::now();
    const af::ValuePlan plan(f);
    const std::chrono::duration<double, std::milli> setup = Clock::now() - start;
    std::cout << "Days " << days << ", scenarios " << count << ", samples " << samples
              << ", plan construction " << setup.count() << " ms\n";
    storage(f, plan);

    auto w = f.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto compact = plan.createWorkspace();
    measure("Ordinary", scenarios, samples, [&](const Buffer& x, Buffer& y) {
        w.setInputs(x);
        f.forward(w);
        for (std::size_t i = 0; i < y.size(); ++i) y[i] = w.value(i);
    });
    measure("Compact ", scenarios, samples, [&](const Buffer& x, Buffer& y) {
        plan.evaluate(compact, x, y);
    });
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_compact_benchmark [--smoke]\n";
        return 2;
    }
    benchmark(smoke);
}
