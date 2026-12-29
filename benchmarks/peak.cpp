// Run exactly one configuration per process. A process high-water mark
// would otherwise include larger configurations from earlier samples.
#include <adjointforge/parallel.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;

std::uint64_t peakBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return counters.PeakWorkingSetSize;
#elif defined(__linux__)
    // Reading the current executable's peak avoids inheriting a large
    // resident set from the parent process at fork.
    std::ifstream status("/proc/self/status");
    std::string field;
    std::uint64_t kib = 0;
    while (status >> field) {
        if (field == "VmHWM:" && status >> kib) return kib*1024;
        std::getline(status, field);
    }
#endif
    return 0;
}

af::Function projection(Size steps) {
    af::Recorder r;
    r.reserveNodes(3 + 2*steps);
    auto balance = r.input(), growth = r.input(), payment = r.input();
    for (Size i = 0; i < steps; ++i) balance = balance*growth + payment;
    return r.finalizeAndReset(balance);
}

// Start several independent cold builds at the same time. Keep all plans
// alive for the process reading. Replay workspaces are created afterwards.
void compile(const af::Function& f, Size workers, double n) {
    std::array<std::promise<void>, 4> ready;
    std::array<std::future<af::Accelerator>, 4> pending;
    std::vector<af::Accelerator> plans;
    plans.reserve(workers);
    // If thread creation fails, destroying the promise wakes waiting tasks
    // before the futures join them. Each task owns its copy of the gate.
    std::promise<void> start;
    const auto gate = start.get_future().share();
    for (Size i = 0; i < workers; ++i) {
        pending[i] = std::async(std::launch::async, [gate, &f, &ready, i] {
            ready[i].set_value();
            gate.wait();
            return af::Accelerator(f, af::Backend::automatic, af::Compilation::jit);
        });
    }
    for (Size i = 0; i < workers; ++i) ready[i].get_future().get();
    const auto begin = Clock::now();
    start.set_value();
    for (Size i = 0; i < workers; ++i) plans.push_back(pending[i].get());
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
    const auto peak = peakBytes();
    std::uint64_t code = 0, maps = 0;
    for (const auto& plan : plans) {
        if (!plan.compiled()) {
            std::cout << "Native compilation unavailable\n";
            return;
        }
        code += plan.codeBytes();
        maps += plan.mappingBytes();
        auto w = plan.createWorkspace();
        const auto rows = plan.width();
        Buffer x(rows*3, 1.0), y(rows), g(x.size());
        plan.evaluate(w, x, rows, y, &g);
        for (Size k = 0; k < rows; ++k)
            if (y[k] != 1+n || g[3*k] != 1 || g[3*k+1] != n*(n+1)/2 || g[3*k+2] != n)
                throw std::runtime_error("Incorrect newly compiled projection");
    }
    std::cout << "Operation Backend Workers Nodes Code_bytes Map_bytes Peak_process_bytes Build_ms\n"
              << "compile " << af::backendName(plans.front().backend()) << ' ' << workers << ' '
              << f.nodeCount() << ' ' << code << ' ' << maps << ' ';
    if (peak) std::cout << peak;
    else std::cout << "unavailable";
    std::cout << ' ' << std::fixed << std::setprecision(6) << elapsed << '\n';
}

struct Scenarios {
    static constexpr Size rows = 129;
    std::string_view mode;
    double n;
    Buffer x, d, values, g, t, h;

    Scenarios(std::string_view operation, Size steps)
        : mode(operation), n(static_cast<double>(steps)), x(3*rows, 1.0), d(3*rows),
          values(rows), g(x.size()), t(rows), h(x.size()) {
        for (Size i = 0; i < rows; ++i) {
            x[3*i] = static_cast<double>(i+1);
            d[3*i+2] = 1.0;
        }
    }

    // Only the payment varies along the direction. At unit growth, each
    // payment contributes one unit to every subsequent opening balance.
    void check(Size count = rows) const {
        const double pairs = n*(n-1)/2;
        for (Size i = 0; i < count; ++i) {
            const Size k = 3*i;
            if (values[i] != x[k]+n ||
                (mode == "jvp" && t[i] != n) ||
                ((mode == "reverse" || mode == "hvp") &&
                 (g[k] != 1.0 || g[k+1] != n*x[k]+pairs || g[k+2] != n)) ||
                (mode == "hvp" && (h[k] != 0 || h[k+1] != pairs || h[k+2] != 0)))
                throw std::runtime_error("Incorrect projection or derivative");
        }
    }

    template<class Pool, class Run>
    void measure(const Pool& pool, af::Backend backend, std::uint64_t map, Run run) const {
        std::array<double, 3> samples{};
        run();
        check();
        for (double& sample : samples) {
            const auto start = Clock::now();
            run();
            sample = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
            check();
        }
        std::sort(samples.begin(), samples.end());
        const auto peak = peakBytes();
        std::cout << "Operation Backend Workers Rows Workspace_bytes Map_bytes Peak_process_bytes Median_ms\n"
                  << mode << ' ' << af::backendName(backend) << ' ' << pool.workers() << ' '
                  << rows << ' ' << pool.workspaceBytes() << ' ' << map << ' ';
        if (peak) std::cout << peak;
        else std::cout << "unavailable";
        std::cout << ' ' << std::fixed << std::setprecision(6) << samples[1] << '\n';
    }

    void ramp(const af::Function& f, Size workers) {
        af::Accelerator plan(f);
        constexpr Size grain = 32;
        const auto start = Clock::now();
        af::ParallelEvaluator pool(plan, workers, af::WorkspaceMode::valuesAndGradients, grain);
        const auto setup = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        std::cout << "Pool_ms " << std::fixed << std::setprecision(6) << setup << '\n'
                  << "Backend Workers Active Rows Workspace_bytes Peak_process_bytes First_ms Median_ms\n";
        for (Size active = 1; active <= workers; active *= 2) {
            const auto count = active*grain;
            auto run = [&] {
                const auto begin = Clock::now();
                pool.evaluate({count, {x.data(), 3*count}, {values.data(), count}}, {g.data(), 3*count});
                const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
                check(count);
                return elapsed;
            };
            const auto first = run();
            std::array<double, 3> samples{run(), run(), run()};
            std::sort(samples.begin(), samples.end());
            const auto peak = peakBytes();
            std::cout << af::backendName(plan.backend()) << ' ' << workers << ' ' << active << ' '
                      << count << ' ' << pool.workspaceBytes() << ' ';
            if (peak) std::cout << peak;
            else std::cout << "unavailable";
            std::cout << ' ' << first << ' ' << samples[1] << '\n';
        }
    }

    void evaluate(const af::Function& f, Size workers) {
        if (mode == "jvp") {
            af::JvpAccelerator plan(f);
            af::ParallelJvpEvaluator pool(plan, workers, 1);
            measure(pool, plan.backend(), 0, [&] { pool.evaluate(x, d, rows, values, t); });
        } else if (mode == "hvp") {
            af::HvpAccelerator plan(f);
            af::ParallelHvpEvaluator pool(plan, workers, 1);
            measure(pool, plan.backend(), 0, [&] { pool.evaluate(x, d, rows, values, g, h); });
        } else {
            const bool grad = mode == "reverse";
            af::Accelerator plan(f);
            af::ParallelEvaluator pool(plan, workers, grad ? af::WorkspaceMode::valuesAndGradients
                                                          : af::WorkspaceMode::valuesOnly, 1);
            measure(pool, plan.backend(), plan.mappingBytes(),
                    [&] { pool.evaluate(x, rows, values, grad ? &g : nullptr); });
        }
    }
};
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 4 && std::string_view(argv[3]) == "--smoke";
    if (argc != 3 && !smoke) return 2;
    const std::string_view operation(argv[1]), workers(argv[2]);
    if ((operation != "values" && operation != "reverse" && operation != "jvp" &&
         operation != "hvp" && operation != "compile" && operation != "ramp") ||
        (workers != "1" && workers != "4")) return 2;
    const Size steps = smoke ? 257 : 65536;
    const Size count = workers == "1" ? 1 : 4;
    if (operation == "compile") compile(projection(steps), count, static_cast<double>(steps));
    else if (operation == "ramp") Scenarios("reverse", steps).ramp(projection(steps), count);
    else Scenarios(operation, steps).evaluate(projection(steps), count);
}
