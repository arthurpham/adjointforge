#pragma once

#include "hvp.hpp"
#include "jvp.hpp"

namespace adjointforge {

struct AcceleratorCacheStats {
    std::size_t entries = 0;
    std::size_t codeBytes = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
};

// Explicit, thread-safe ownership. Same-key cold callers share a build.
// Distinct plans may compile concurrently on their requesting threads.
class AcceleratorCache {
    struct State;
    std::unique_ptr<State> state_;
public:
    explicit AcceleratorCache(std::size_t maxEntries, std::size_t maxCodeBytes = 16u * 1024u * 1024u);
    ~AcceleratorCache();
    AcceleratorCache(const AcceleratorCache&) = delete;
    AcceleratorCache& operator=(const AcceleratorCache&) = delete;

    Accelerator get(const Function& function, Backend backend = Backend::automatic,
                    Compilation mode = Compilation::interpret);
    Accelerator get(const Function& function, Backend backend, Compilation mode, MathMode math);
    // Distinct plans for the same program share a single LRU and code budget.
    JvpAccelerator getJvp(const Function& function, Backend backend = Backend::automatic,
                          Compilation mode = Compilation::interpret);
    JvpAccelerator getJvp(const Function& function, Backend backend, Compilation mode, MathMode math);
    HvpAccelerator getHvp(const Function& function, Backend backend = Backend::automatic,
                          Compilation mode = Compilation::interpret);
    HvpAccelerator getHvp(const Function& function, Backend backend, Compilation mode, MathMode math);
    AcceleratorCacheStats stats() const;
    // Detach outstanding builds so their results cannot repopulate this cache.
    void clear();
};

} // namespace adjointforge
