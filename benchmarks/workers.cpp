#include <adjointforge/custom.hpp>
#include <adjointforge/parallel.hpp>
#include <adjointforge/reduction.hpp>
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
constexpr auto prices = af::WorkspaceMode::valuesOnly;

template<class Run, class Verify>
void measure(const char* label, Size rows, Size calls, Size samples, Run run, Verify verify) {
    std::array<Buffer, 2> times{Buffer(samples), Buffer(samples)};
    for (Size round = 0; round <= samples; ++round) {
        for (Size index = 0; index < 2; ++index) {
            const Size k = (round+index)%2;
            auto start = Clock::now();
            for (Size call = 0; call < calls; ++call) run(k);
            const auto dt = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
            if (round) times[k][round-1] = dt/static_cast<double>(calls);
            verify();
        }
    }
    for (Size k = 0; k < times.size(); ++k) {
        auto& t = times[k];
        std::sort(t.begin(), t.end());
        std::cout << label << " " << rows << " " << (k == 0 ? 1 : 4) << " " << calls << " "
                  << std::fixed << std::setprecision(6) << t[samples/2] << '\n';
    }
}

// Vary the number of eligible workers without changing the pool.
void dispatch(Size samples) {
    af::Recorder r;
    const auto x = r.input();
    af::Accelerator a(r.finalize(x*x+2*x), af::Backend::scalar);
    af::ParallelEvaluator one(a, 1, prices, 32), four(a, 4, prices, 32);
    for (Size rows : {64u, 128u}) {
        Buffer inputs(rows), values(rows), expected(rows);
        for (Size i = 0; i < rows; ++i) {
            inputs[i] = static_cast<double>(i);
            expected[i] = inputs[i]*(inputs[i]+2);
        }
        measure(rows == 64 ? "Partial" : "Full", rows, samples == 1 ? 2 : 4096, samples,
                [&](Size k) { (k ? four : one).evaluate(inputs, rows, values); },
                [&] { if (values != expected) throw std::runtime_error("Dispatch mismatch"); });
    }
}

// A deterministic callback puts all the expensive rows at the start.
// Repeated additions are exact for the integer-valued input sample.
void skew(Size samples) {
    const Size rows = samples == 1 ? 512 : 8192;
    af::CustomUnary routine([](double v) {
        if (v >= 0.0) return v;
        double total = 0;
        for (int j = 0; j < 512; ++j) total += v;
        return total;
    }, [](double v) { return v < 0 ? 512.0 : 1.0; });
    af::Recorder r;
    af::Accelerator a(r.finalize(routine(r.input())), af::Backend::scalar);
    af::ParallelEvaluator one(a, 1, prices, 16), four(a, 4, prices, 16);
    Buffer x(rows), y(rows), expected(rows);
    for (Size i = 0; i < rows; ++i) {
        x[i] = static_cast<double>(i) - static_cast<double>(rows/4);
        expected[i] = x[i]*(x[i] < 0 ? 512.0 : 1.0);
    }
    measure("Skew", rows, samples == 1 ? 1 : 16, samples,
            [&](Size k) { (k ? four : one).evaluate(x, rows, y); },
            [&] { if (y != expected) throw std::runtime_error("Skew mismatch"); });
}

void smallGroups(Size samples) {
    const Size rows = samples == 1 ? 515 : 262144;
    af::Recorder r;
    const auto x = r.input(), z = r.input();
    af::Accelerator a(r.finalize(x*z), af::Backend::automatic, af::Compilation::jit);
    std::cout << "Group plan, " << af::backendName(a.backend())
              << (a.compiled() ? " JIT" : " interpreted") << '\n';
    af::LoopReducer one(a, 1, {4, 1, 0}), four(a, 1, {4, 4, 0});
    Buffer values(rows);
    double expected = 0;
    for (Size i = 0; i < rows; ++i) {
        values[i] = static_cast<double>(i%16);
        expected += values[i];
    }
    const double shared = 2.0;
    double sum = 0, slope = 0;
    measure("Groups", rows, samples == 1 ? 1 : 16, samples, [&](Size k) {
        (k ? four : one).reduce(rows, {&shared, 1}, {values.data(), rows}, {{&sum, 1}, {&slope, 1}});
    }, [&] {
        if (sum != expected*shared || slope != expected)
            throw std::runtime_error("Group mismatch");
    });
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) return 2;
    const Size samples = smoke ? 1 : 7;
    std::cout << "Worker dispatch, samples " << samples << '\n'
              << "Case Rows Workers Calls Median_us\n";
    dispatch(samples);
    skew(samples);
    smallGroups(samples);
}
