#include <adjointforge/parallel.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr Size dates = 20, trades = 128;

// Average discounted positive exposure of a forward strip. The market
// inputs are simulated forwards. All coefficients are binary fractions.
af::Function strip() {
    af::Recorder recorder;
    std::vector<af::Scalar> market;
    for (Size i = 0; i < dates; ++i) market.push_back(recorder.input());
    af::Scalar loss = 0.0;
    for (Size i = 0; i < dates; ++i) {
        af::Scalar net = 0.0;
        for (Size j = 0; j < trades; ++j) {
            const double quantity = 1.0 + (j % 4)*0.25;
            const double strike = 100.0 + (static_cast<double>(j/4) - 15.5)*0.125;
            net += (market[i] - strike)*quantity;
        }
        loss += af::select(net > 0.0, net, 0.0) * ((64.0-i)/64.0);
    }
    return recorder.finalizeAndReset(loss / static_cast<double>(dates));
}

// Sum the quantities and use symmetry of the strikes. The derivative
// at a net value of zero follows the inactive branch.
void verify(const Buffer& x, const Buffer& y, const Buffer& g) {
    for (Size row = 0; row < y.size(); ++row) {
        double total = 0;
        for (Size i = 0; i < dates; ++i) {
            const Size k = row*dates+i;
            const double weight = 176.0 * ((64.0-i)/64.0);
            const double value = x[k] - 100.0;
            if (value > 0) total += value * weight;
            const double expected = value > 0 ? weight/dates : 0.0;
            if (!(std::abs(g[k]-expected) <= 1e-12))
                throw std::runtime_error("Incorrect exposure derivative");
        }
        if (!(std::abs(y[row]-total/dates) <= 1e-11))
            throw std::runtime_error("Incorrect exposure");
    }
}
template<class Verify>
void measure(const af::Function& f, Size rows, Size samples, const Buffer& x,
             Verify validate, const char* prefix) {
    Buffer y(rows), g(x.size());
    for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
        const af::Accelerator plan(f, af::Backend::automatic, mode);
        for (Size workers : {1, 4}) {
            af::ParallelEvaluator pool(plan, workers, af::WorkspaceMode::valuesAndGradients, 1);
            Buffer times;
            for (Size k = 0; k <= samples; ++k) {
                const auto start = Clock::now();
                pool.evaluate(x, rows, y, &g);
                const auto end = Clock::now();
                if (k) times.push_back(std::chrono::duration<double, std::milli>(end-start).count());
                validate(x, y, g);
            }
            std::sort(times.begin(), times.end());
            std::cout << prefix << (plan.compiled() ? "JIT" : "Interpreter") << ' '
                      << af::backendName(plan.backend()) << ' ' << workers << ' ' << f.nodeCount()
                      << ' ' << plan.codeBytes() << ' ' << plan.mappingBytes() << ' '
                      << pool.workspaceBytes() << ' ' << times[samples/2] << '\n';
        }
    }
}

// Each payment is conditional on the same exercise decision. All
// coefficients and inputs are dyadic, allowing exact verification.
void ratios(bool smoke) {
    constexpr Size periods = 257;
    const Size rows = smoke ? 67 : 4099;
    af::Recorder r;
    const auto amount = r.input(), basis = r.input(), exercise = r.input();
    af::Scalar total = 0.0;
    double weight = 0.0;
    for (Size k = 0; k < periods; ++k) {
        const double factor = static_cast<double>(1u << (k%4));
        total += af::select(exercise > 0.0, amount/(basis*factor), 0.0);
        weight += 1.0/factor;
    }
    const auto f = r.finalizeAndReset(total);
    const auto validate = [weight](const Buffer& in, const Buffer& y, const Buffer& g) {
        for (Size j = 0; j < y.size(); ++j) {
            const Size k = 3*j;
            const double scale = in[k+2] > 0.0 ? weight/in[k+1] : 0.0;
            if (y[j] != scale*in[k] || g[k] != scale ||
                g[k+1] != -scale*in[k]/in[k+1] || g[k+2] != 0.0)
                throw std::runtime_error("Incorrect conditional payment or gradient");
        }
    };
    Buffer x(3*rows);
    std::cout << "Exercise Mode Backend Workers Nodes Code_bytes Map_bytes Workspace_bytes Median_ms\n";
    for (Size pattern : {0, 1, 2}) {
        for (Size j = 0; j < rows; ++j) {
            x[3*j] = j%2 ? -1.25 : 0.75;
            x[3*j+1] = j%3 ? 0.5 : 2.0;
            x[3*j+2] = pattern == 0 || (pattern == 1 && j%2) ? 1.0 : -1.0;
        }
        measure(f, rows, smoke ? 1 : 7, x, validate,
                pattern == 0 ? "All " : pattern == 1 ? "Mixed " : "None ");
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string_view(argv[1]) == "--ratios") {
        const bool small = argc == 3 && std::string_view(argv[2]) == "--smoke";
        if (argc != 2 && !small) return 2;
        ratios(small);
        return 0;
    }
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) return 2;
    const Size rows = smoke ? 67 : 8195, samples = smoke ? 1 : 7;
    Buffer x(rows*dates);
    std::uint32_t state = 17;
    for (auto& v : x) {
        state = state*1664525u + 1013904223u;
        v = 96.0 + (state >> 24)/32.0;
    }
    std::fill_n(x.begin(), dates, 100.0);

    std::cout << "Mode Backend Workers Nodes Code_bytes Map_bytes Workspace_bytes Median_ms\n";
    measure(strip(), rows, samples, x, verify, "");
}
