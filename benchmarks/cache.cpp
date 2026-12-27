#include <adjointforge/cache.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Clock = std::chrono::steady_clock;

template<class Make>
double median(std::size_t count, Make make, std::size_t& checksum) {
    std::vector<double> samples;
    for (int pass = 0; pass < 7; ++pass) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < count; ++i) {
            const auto plan = make();
            checksum += plan.codeBytes() + plan.width();
        }
        const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
        samples.push_back(elapsed.count() / static_cast<double>(count));
    }
    std::sort(samples.begin(), samples.end());
    return samples[3];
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
    auto scratch = plan.createWorkspace();
    std::vector<double> inputs(33, 1.0), values(33), gradients(33);
    cache.get(f, target, mode).evaluate(scratch, inputs, 33, values, &gradients);
    for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i] != 97.0 || gradients[i] != 1.0 + 96.0 * 97.0 / 2.0) throw std::runtime_error("Cache replay");
    std::size_t sum = 0;
    const std::size_t lookups = smoke ? 10 : 50000;
    const auto cold = median(smoke ? 1 : 100, [&] { return af::Accelerator(f, target, mode); }, sum);
    const auto hot = median(lookups, [&] { return cache.get(f, target, mode); }, sum);
    const auto stats = cache.stats();
    if (stats.misses != 1 || stats.hits != 1 + 7 * lookups) return 1;
    std::cout << af::backendName(plan.backend()) << ", " << f.nodeCount() << " nodes, "
              << plan.codeBytes() << " bytes of code\n"
              << "Fresh plan construction and destruction (ns) " << cold << '\n'
              << "Single-entry cache hit and handle destruction (ns) " << hot << '\n'
              << "Checksum " << sum << '\n';
}
