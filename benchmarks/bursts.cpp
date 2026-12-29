// Separate the first risk request after a pause from the next seven.
// All prices and derivatives are checked outside the timed intervals.
#include <adjointforge/parallel.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr Size calls = 8, steps = 256, grain = 32;

af::Accelerator plan() {
    af::Recorder r;
    auto balance = r.input(), growth = r.input(), payment = r.input();
    for (Size i = 0; i < steps; ++i) balance = balance * growth + payment;
    return af::Accelerator(r.finalizeAndReset(balance), af::Backend::automatic, af::Compilation::jit);
}

struct Request {
    Buffer x, value, gradient;
    explicit Request(Size rows) : x(3*rows), value(rows), gradient(3*rows) {}

    void prepare(Size sequence) {
        for (Size i = 0; i < value.size(); ++i) {
            x[3*i] = static_cast<double>(1 + sequence * value.size() + i);
            x[3*i+1] = 1.;
            x[3*i+2] = .25;
        }
        const auto missing = std::numeric_limits<double>::quiet_NaN();
        std::fill(value.begin(), value.end(), missing);
        std::fill(gradient.begin(), gradient.end(), missing);
    }

    void verify() const {
        constexpr double n = static_cast<double>(steps);
        for (Size i = 0; i < value.size(); ++i) {
            const auto start = x[3*i];
            if (value[i] != start + n/4 || gradient[3*i] != 1 ||
                gradient[3*i+1] != n*start + n*(n-1)/8 || gradient[3*i+2] != n)
                throw std::runtime_error("Incorrect projection or gradient in burst");
        }
    }
};

void report(const char* name, Size rows, Size workers, Buffer& samples) {
    std::sort(samples.begin(), samples.end());
    const auto n = samples.size();
    const auto median = (samples[(n-1)/2] + samples[n/2])/2;
    std::cout << name << ' ' << rows << ' ' << workers << ' ' << n << ' '
              << median << ' ' << samples[(95*n-1)/100] << ' ' << samples[(99*n-1)/100] << '\n';
}

void measure(const af::Accelerator& model, Size rows, Size workers, Size bursts) {
    af::ParallelEvaluator pool(model, workers, af::WorkspaceMode::valuesAndGradients, grain);
    std::vector<Request> requests;
    requests.reserve(calls);
    for (Size i = 0; i < calls; ++i) requests.emplace_back(rows);
    Buffer gaps(bursts), first(bursts), rest(bursts*(calls-1));
    constexpr auto pause = std::chrono::milliseconds(1);
    using Micros = std::chrono::duration<double, std::micro>;
    for (Size b = 0; b <= bursts; ++b) {
        for (Size i = 0; i < calls; ++i) requests[i].prepare(b*calls+i);
        const auto start = Clock::now();
        do {
            std::this_thread::sleep_for(pause);
        } while (Clock::now()-start < pause);
        std::array<double, calls> elapsed{};
        double gap = 0;
        for (Size i = 0; i < calls; ++i) {
            auto& r = requests[i];
            const auto before = Clock::now();
            pool.evaluate(r.x, rows, r.value, &r.gradient);
            const auto after = Clock::now();
            elapsed[i] = Micros(after-before).count();
            if (!i) gap = Micros(before-start).count();
        }
        for (const auto& job : requests) job.verify();
        if (!b) continue;
        gaps[b-1] = gap;
        first[b-1] = elapsed.front();
        std::copy(elapsed.begin()+1, elapsed.end(), rest.data()+(b-1)*(calls-1));
    }
    report("Gap", rows, workers, gaps);
    report("First", rows, workers, first);
    report("Next", rows, workers, rest);
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) return 2;
    const auto model = plan();
    std::cout << "Projection bursts, " << af::backendName(model.backend())
              << (model.compiled() ? " JIT" : " interpreted") << ", " << steps << " payments\n"
              << "Phase Rows Workers Samples Median_us P95_us P99_us\n"
              << std::fixed << std::setprecision(3);
    for (Size rows : {64u, 128u, 1024u})
        for (Size workers : {1u, 2u, 4u})
            measure(model, rows, workers, smoke ? 2 : 256);
}
