#include <adjointforge/parallel.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;

af::Function projection(Size steps, bool sums) {
    af::Recorder r;
    r.reserveNodes(3 + 2*steps);
    auto balance = r.input(), growth = r.input(), coupon = r.input();
    for (Size k = 0; k < steps; ++k) {
        if (sums) balance = balance + growth + coupon;
        else balance = balance*growth + coupon;
    }
    return r.finalizeAndReset(balance);
}

struct Scenarios {
    Buffer x, y, d;
    const Size steps;

    Scenarios(Size rows, Size n) : x(3*rows), y(rows), d(3*rows), steps(n) {
        for (Size i = 0; i < rows; ++i) {
            x[3*i] = static_cast<double>(i%16 + 1);
            x[3*i+1] = 1.0;
            x[3*i+2] = static_cast<double>(i%8)/16;
        }
    }

    // At unit growth the balance is linear in time. Sum the opening
    // balances for the growth derivative. All quantities are exact.
    double verify(bool sums) const {
        const auto n = static_cast<double>(steps);
        double total = 0;
        for (Size i = 0; i < y.size(); ++i) {
            const auto open = x[3*i], payment = x[3*i+2];
            if (y[i] != open + n*(payment + (sums ? 1.0 : 0.0)) || d[3*i] != 1.0 || d[3*i+2] != n ||
                d[3*i+1] != (sums ? n : n*open + (n*(n-1)/2)*payment))
                throw std::runtime_error("Incorrect projected balance or gradient");
            total += y[i];
        }
        return total;
    }
};
} // namespace

int main(int argc, char** argv) {
    const bool sums = argc >= 2 && std::string_view(argv[1]) == "--sums";
    const int first = sums ? 2 : 1;
    const bool smoke = argc == first + 1 && std::string_view(argv[first]) == "--smoke";
    if (argc != first && !smoke) return 2;
    const Size steps = smoke && !sums ? 257 : 4096, rows = smoke ? 67 : 4096, samples = smoke ? 1 : 7;
    const auto f = projection(steps, sums);
    const af::Accelerator plan(f, af::Backend::automatic, af::Compilation::jit);
    constexpr auto mode = af::WorkspaceMode::valuesAndGradients;
    af::ParallelEvaluator one(plan, 1, mode, 1), four(plan, 4, mode, 1);
    std::array<af::ParallelEvaluator*, 2> pools{&one, &four};
    std::array<Buffer, 2> times{Buffer(samples), Buffer(samples)};
    Scenarios batch(rows, steps);
    double total = 0;
    for (Size cycle = 0; cycle <= samples; ++cycle) {
        for (Size j = 0; j < pools.size(); ++j) {
            const auto k = (cycle+j)%pools.size();
            auto start = Clock::now();
            pools[k]->evaluate(batch.x, rows, batch.y, &batch.d);
            auto elapsed = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
            if (cycle) times[k][cycle-1] = elapsed;
            total = batch.verify(sums);
        }
    }
    std::cout << (sums ? "Packed sums, " : "Packed reverse, ") << af::backendName(plan.backend())
              << (plan.compiled() ? " JIT" : " interpreted") << ", rows " << rows
              << ", nodes " << f.nodeCount() << ", samples " << samples << '\n'
              << "Shared map bytes " << plan.mappingBytes() << ", code bytes " << plan.codeBytes() << '\n'
              << "Workers Workspace_bytes Median_ms Total\n";
    for (Size k = 0; k < pools.size(); ++k) {
        auto& t = times[k];
        std::sort(t.begin(), t.end());
        std::cout << pools[k]->workers() << " " << pools[k]->workspaceBytes() << " "
                  << std::fixed << std::setprecision(6) << t[samples/2] << " " << total << '\n';
    }
}
