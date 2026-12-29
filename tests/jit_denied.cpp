#include "jit_memory.hpp"
#include <adjointforge/cache.hpp>
#include <adjointforge/hvp.hpp>
#include <adjointforge/jvp.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <new>

namespace {
std::atomic<std::size_t> requests{0}, releases{0}, requestedBytes{0};
std::atomic<bool> pauseNext{false};
enum class Denial { allocation, growth, publication };
Denial denial = Denial::allocation;
unsigned publications = 0, expansions = 0;
std::promise<void> blocked;
std::shared_future<void> resume;

bool cacheProgress(const adjointforge::Function& f) {
    namespace af = adjointforge;
    constexpr auto target = af::Backend::sse2;
    constexpr auto jit = af::Compilation::jit;
    using namespace std::chrono_literals;
    af::AcceleratorCache cache(3);
    const auto warm = cache.get(f, target);
    auto scratch = warm.createWorkspace();
    std::future<af::HvpAccelerator> first, other;
    // Destruction of the promise also releases the allocator if launch fails.
    std::promise<void> release;
    resume = release.get_future().share();
    auto entered = blocked.get_future();
    pauseNext = true;
    first = std::async(std::launch::async, [&] { return cache.getHvp(f, target, jit); });
    if (entered.wait_for(20s) != std::future_status::ready) return false;
    other = std::async(std::launch::async, [&] {
        std::vector<double> x(2, 2), v(2);
        cache.get(f, target).evaluate(scratch, x, 2, v);
        cache.getJvp(f, target, jit);
        const auto s = cache.stats();
        if (v[0] != 5 || s.hits != 1 || s.misses != 2 || s.entries != 2)
            throw std::runtime_error("Unrelated lookup stalled or charged a pending build");
        cache.clear();
        // The same key after a clear must start a new build.
        return cache.getHvp(f, target, jit);
    });
    const auto status = other.wait_for(20s);
    release.set_value();
    const auto old = first.get(), current = other.get();
    const auto s = cache.stats();
    if (status != std::future_status::ready || s.entries != 1 || s.hits ||
        s.misses != 1 || s.codeBytes || s.evictions) return false;
    auto h = cache.getHvp(f, target, jit).createWorkspace();
    std::vector<double> matrix(1);
    current.hessian(h, {2}, matrix);
    if (matrix[0] != 2 || cache.stats().hits != 1) return false;
    try {
        old.hessian(h, {2}, matrix);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}
} // namespace

// No executable memory here. Fail independently at reservation, extension
// and publication. The two late failures run on the caller alone.
namespace adjointforge::detail {
std::uint8_t* CodeMemory::grow(std::size_t required, std::size_t hint) noexcept {
    if (address_) {
        ++expansions;
        return nullptr;
    }
    ++requests;
    requestedBytes = required;
    if (pauseNext.exchange(false)) {
        blocked.set_value();
        resume.wait();
    }
    if (denial == Denial::allocation) return nullptr;
    writable_ = denial == Denial::growth ? required : (std::max)(std::size_t{4096}, hint);
    address_ = new(std::nothrow) std::uint8_t[writable_]{};
    return address_;
}
bool CodeMemory::publish(std::size_t) noexcept {
    ++publications;
    return false;
}
CodeMemory::~CodeMemory() noexcept {
    delete[] address_;
    ++releases;
}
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

    if (!cacheProgress(f) || requests != releases) return 7;
    for (auto reason : {Denial::growth, Denial::publication}) {
        denial = reason;
        af::Accelerator fallback(f, af::Backend::sse2, af::Compilation::jit);
        if (fallback.compiled() || fallback.codeBytes() || requests != releases) return 10;
        auto w = fallback.createWorkspace();
        std::vector<double> points{2, -3}, y(2), g(2);
        fallback.evaluate(w, points, 2, y, &g);
        if (y[0] != 5 || y[1] != 10 || g[0] != 4 || g[1] != -6) return 11;
    }
    if (expansions != 1 || publications != 1) return 12;
    denial = Denial::allocation;
    // The slot schedule survives a denied native allocation. Its checked
    // interpreter needs neither the native unit vector nor its zero vector.
    auto z = x;
    for (int i = 0; i < 300; ++i) z += 1.0;
    af::Accelerator large(recorder.finalize(z), af::Backend::sse2, af::Compilation::jit);
    if (large.compiled() || !large.mappingBytes() || releases != requests) return 8;
    auto workLarge = large.createWorkspace();
    std::vector<double> points{2, -4, 6}, values(3), slopes(3);
    large.evaluate(workLarge, points, 3, values, &slopes);
    if (values != std::vector<double>{302, 296, 306} || slopes != std::vector<double>(3, 1)) return 9;
    auto scratch = engine.createWorkspace();
    std::vector<double> input{2.0, -3.0, 0.0, 1.5, 4.0};
    std::vector<double> price(input.size()), gradient(input.size());
    const af::HvpAccelerator second(f, af::Backend::sse2, af::Compilation::jit);
    if (second.compiled() || second.compiledHvp() || second.backend() != af::Backend::sse2 || releases != requests)
        return 2;
    const auto attempts = requests.load();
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
