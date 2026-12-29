#include <adjointforge/cache.hpp>
#include <adjointforge/hvp.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <future>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Clock = std::chrono::steady_clock;
constexpr std::size_t samples = 7;

template<class Make>
double median(std::size_t count, Make make, std::uint64_t& checksum) {
    std::array<double, samples> times{};
    for (auto& time : times) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < count; ++i) {
            const auto plan = make();
            checksum += plan.codeBytes() + plan.width();
        }
        const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
        time = elapsed.count() / static_cast<double>(count);
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}
constexpr std::size_t callers = 4;
using Models = std::vector<af::Function>;

Models record(std::size_t steps) {
    Models models;
    for (std::size_t i = 0; i < callers; ++i) {
        af::Recorder r;
        auto x = r.input(), y = x;
        const double offset = static_cast<double>(i+1);
        for (std::size_t k = 0; k < steps; ++k) y = y*x + offset;
        models.push_back(r.finalize(y));
    }
    return models;
}

struct ColdTarget {
    af::Backend backend = af::Backend::automatic;
    bool native = false;
};

double coldBatch(const Models& models, std::size_t steps, bool parallel, bool shared,
                 ColdTarget& target) {
    af::AcceleratorCache cache(callers);
    std::array<std::optional<af::HvpAccelerator>, callers> plans;
    auto prepare = [&](std::size_t i) {
        plans[i] = cache.getHvp(models[shared ? 0 : i], af::Backend::automatic, af::Compilation::jit);
    };
    std::array<std::future<void>, callers> jobs;
    std::promise<void> start;
    if (parallel) {
        const auto gate = start.get_future().share();
        for (std::size_t i = 0; i < callers; ++i)
            jobs[i] = std::async(std::launch::async, [&, i, gate] { gate.wait(); prepare(i); });
    }
    const auto begin = Clock::now();
    if (parallel) {
        start.set_value();
        for (auto& job : jobs) job.get();
    } else {
        for (std::size_t i = 0; i < callers; ++i) prepare(i);
    }
    const std::chrono::duration<double, std::micro> elapsed = Clock::now() - begin;
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < callers; ++i) {
        if (target.backend == af::Backend::automatic)
            target = {plans[i]->backend(), plans[i]->compiledHvp()};
        if (target.backend != plans[i]->backend() || target.native != plans[i]->compiledHvp())
            throw std::runtime_error("Inconsistent cold cache target");
        auto w = plans[shared ? 0 : i]->createWorkspace();
        std::vector<double> x(9,1), y(9), g(9), p(9);
        plans[i]->evaluate(w, x, x, x.size(), y, g, p);
        const double n = static_cast<double>(steps);
        const double offset = shared ? 1.0 : static_cast<double>(i+1);
        for (std::size_t k = 0; k < x.size(); ++k)
            if (y[k] != 1+offset*n || g[k] != n+1+offset*n*(n-1)/2 ||
                p[k] != n*(n+1)+offset*n*(n-1)*(n-2)/3)
                throw std::runtime_error("Concurrent cache replay mismatch");
        if (!shared || i == 0) bytes += plans[i]->codeBytes();
    }
    const auto stats = cache.stats();
    const auto entries = shared ? 1u : callers;
    if (stats.entries != entries || stats.misses != entries || stats.hits != callers - entries ||
        stats.codeBytes != bytes || stats.evictions)
        throw std::runtime_error("Concurrent cache accounting mismatch");
    return elapsed.count();
}

void concurrent(bool smoke) {
    const std::size_t steps = smoke ? 64 : 4096;
    const auto models = record(steps);
    ColdTarget target;
    std::array<std::vector<double>, 3> times;
    const auto count = smoke ? 1u : samples;
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j < times.size(); ++j) {
            const auto test = (i+j)%times.size();
            times[test].push_back(coldBatch(models, steps, test != 0, test == 2, target));
        }
    std::cout << "Cold HVP cache, " << callers << " requests, " << models[0].nodeCount()
              << " nodes per model, samples " << count << ", " << af::backendName(target.backend)
              << (target.native ? " JIT" : " interpreted") << "\nKeys Callers MedianUs\n";
    for (std::size_t k = 0; k < times.size(); ++k) {
        auto& t = times[k];
        std::sort(t.begin(), t.end());
        std::cout << (k == 2 ? 1u : callers) << ' ' << (k ? callers : 1u)
                  << ' ' << t[count/2] << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) return 2;
    af::Recorder r;
    auto x = r.input();
    auto value = x;
    for (int i = 0; i < 96; ++i) value = value * x + 1.0;
    const auto f = r.finalize(value);
    const auto target = af::Backend::automatic;
    const auto mode = af::Compilation::jit;
    af::AcceleratorCache cache(8);
    const auto plan = cache.get(f, target, mode);
    const auto hvp = cache.getHvp(f, target, mode);
    constexpr std::size_t rows = 33;
    std::vector<double> inputs(rows, 1.0), values(rows), gradients(rows), directions(rows), products(rows);

    // f(x) = x^97 + sum of x^k for k = 0 through 95. At x = 1 the
    // derivatives are sums of k and k*(k-1), both exactly representable.
    constexpr double slope = 1.0 + 96.0 * 97.0 / 2.0;
    constexpr double curvature = 97.0 * 96.0 + 95.0 * 96.0 * 94.0 / 3.0;
    for (std::size_t i = 0; i < rows; ++i)
        directions[i] = (static_cast<double>(i) - 16.0) / 8.0;

    // Retrieve a second handle for each workspace and leave that entry
    // first in the shared list immediately before its timed hit loop.
    auto scratch = plan.createWorkspace();
    cache.get(f, target, mode).evaluate(scratch, inputs, rows, values, &gradients);
    for (std::size_t i = 0; i < rows; ++i)
        if (values[i] != 97.0 || gradients[i] != slope) throw std::runtime_error("Cache replay");

    std::uint64_t sum = 0;
    const std::size_t fresh = smoke ? 1 : 100, lookups = smoke ? 10 : 50000;
    const auto cold = median(fresh, [&] { return af::Accelerator(f, target, mode); }, sum);
    const auto hot = median(lookups, [&] { return cache.get(f, target, mode); }, sum);

    auto hvpScratch = hvp.createWorkspace();
    std::fill(values.begin(), values.end(), -1.0);
    std::fill(gradients.begin(), gradients.end(), -1.0);
    cache.getHvp(f, target, mode).evaluate(hvpScratch, inputs, directions, rows,
                                           values, gradients, products);
    for (std::size_t i = 0; i < rows; ++i)
        if (values[i] != 97.0 || gradients[i] != slope || products[i] != curvature * directions[i])
            throw std::runtime_error("HVP cache replay");

    const auto hvpCold = median(fresh, [&] { return af::HvpAccelerator(f, target, mode); }, sum);
    const auto hvpHot = median(lookups, [&] { return cache.getHvp(f, target, mode); }, sum);
    const auto stats = cache.stats();
    if (stats.entries != 2 || stats.misses != 2 || stats.hits != 2 * (1 + samples * lookups) ||
        stats.evictions != 0 || stats.codeBytes != plan.codeBytes() + hvp.codeBytes())
        throw std::runtime_error("Unexpected shared cache accounting");

    std::cout << af::backendName(plan.backend()) << ", " << f.nodeCount() << " nodes, "
              << plan.codeBytes() << " bytes of first-order code\n"
              << "Fresh plan construction and destruction (ns) " << cold << '\n'
              << "Cache hit and handle destruction (ns) " << hot << '\n'
              << af::backendName(hvp.backend()) << ", " << hvp.codeBytes() << " bytes of HVP plan code, "
              << (hvp.compiledHvp() ? "HVP JIT" : hvp.compiled() ? "first-order JIT" : "interpreted") << '\n'
              << "Fresh HVP plan construction and destruction (ns) " << hvpCold << '\n'
              << "HVP cache hit and handle destruction (ns) " << hvpHot << '\n'
              << "Checksum " << sum << '\n';
    concurrent(smoke);
}
