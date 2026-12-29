#include "jit_memory.hpp"
#include <adjointforge/hvp.hpp>
#include <adjointforge/jvp.hpp>
#include <iostream>

namespace {
std::size_t requests = 0;
std::size_t releases = 0;
std::size_t requestedBytes = 0;
} // namespace

// This executable links the real compiler and dispatcher with this test double
// in place of the OS allocator. The default null address signals denial.
namespace adjointforge::detail {
CodeMemory::CodeMemory(const std::vector<std::uint8_t>& bytes) noexcept : size_(bytes.size()) {
    ++requests;
    requestedBytes = size_;
}
CodeMemory::~CodeMemory() noexcept { ++releases; }
} // namespace adjointforge::detail

int main() {
    namespace af = adjointforge;
    if (!af::isAvailable(af::Backend::sse2)) {
        std::cerr << "SSE2 is unavailable on this host\n";
        return 77;
    }

    af::Recorder recorder;
    auto x = recorder.input();
    auto f = recorder.finalize(x * x + 1.0);
    af::Accelerator engine(f, af::Backend::sse2, af::Compilation::jit);
    if (!requests || !requestedBytes || releases != requests) {
        std::cerr << "Expected an attempted and discarded native allocation\n";
        return 1;
    }
    if (engine.compiled() || engine.codeBytes() || engine.backend() != af::Backend::sse2) {
        std::cerr << "Denied execution should retain the selected SIMD interpreter\n";
        return 1;
    }

    auto scratch = engine.createWorkspace();
    std::vector<double> input{2.0, -3.0, 0.0, 1.5, 4.0};
    std::vector<double> price(input.size()), gradient(input.size());
    const af::HvpAccelerator second(f, af::Backend::sse2, af::Compilation::jit);
    if (second.compiled() || second.compiledHvp() || second.backend() != af::Backend::sse2 || releases != requests)
        return 2;
    const auto attempts = requests;
    const auto shared = second.firstOrder();
    const auto jvp = second.jvp();
    if (requests != attempts || shared.compiled() || jvp.compiled() ||
        shared.backend() != af::Backend::sse2 || jvp.backend() != af::Backend::sse2) return 6;
    auto work = second.createWorkspace();
    std::vector<double> product(input.size());
    const af::JvpAccelerator first(f, af::Backend::sse2, af::Compilation::jit);
    if (first.compiled() || first.backend() != af::Backend::sse2 || releases != requests)
        return 4;
    auto directional = first.createWorkspace();
    first.evaluate(directional, input, input, input.size(), price, product);
    for (std::size_t i = 0; i < input.size(); ++i)
        if (product[i] != 2 * input[i] * input[i]) return 5;
    second.evaluate(work, input, input, input.size(), price, gradient, product);
    for (std::size_t i = 0; i < input.size(); ++i)
        if (product[i] != 2 * input[i]) return 3;
    engine.evaluate(scratch, input, input.size(), price, &gradient);
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (price[i] != input[i] * input[i] + 1.0 || gradient[i] != 2.0 * input[i]) {
            std::cerr << "Invalid fallback result on row " << i << '\n';
            return 1;
        }
    }
}
