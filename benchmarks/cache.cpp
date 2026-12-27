#include <adjointforge/cache.hpp>
#include <adjointforge/hvp.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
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
}
