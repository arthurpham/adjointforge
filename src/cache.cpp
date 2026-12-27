#include <adjointforge/cache.hpp>
#include <list>
#include <mutex>

namespace adjointforge {

struct AcceleratorCache::State {
    struct Entry {
        // The accelerator keeps this immutable program alive, preventing
        // address reuse for as long as the key is in the list.
        const detail::Program* program;
        Backend backend;
        Compilation mode;
        Accelerator accelerator;
    };

    const std::size_t maxEntries, maxCodeBytes;
    std::mutex mutex;
    std::list<Entry> recent;
    AcceleratorCacheStats stats;

    State(std::size_t entries, std::size_t bytes) : maxEntries(entries), maxCodeBytes(bytes) {}
};

AcceleratorCache::AcceleratorCache(std::size_t maxEntries, std::size_t maxCodeBytes)
    : state_(std::make_unique<State>(maxEntries, maxCodeBytes)) {}
AcceleratorCache::~AcceleratorCache() = default;

Accelerator AcceleratorCache::get(const Function& f, Backend backend, Compilation mode) {
    auto& s = *state_;
    // Serialize construction as well as lookup so concurrent cold requests
    // retain only one copy of generated code. Evaluation takes no cache lock.
    std::lock_guard<std::mutex> lock(s.mutex);
    const auto* key = f.program_.get();
    for (auto it = s.recent.begin(); it != s.recent.end(); ++it) {
        if (it->program == key && it->backend == backend && it->mode == mode) {
            s.recent.splice(s.recent.begin(), s.recent, it);
            ++s.stats.hits;
            return it->accelerator;
        }
    }
    ++s.stats.misses;
    Accelerator result(f, backend, mode);
    const auto bytes = result.codeBytes();
    if (!s.maxEntries || bytes > s.maxCodeBytes) return result;

    // Insert before evicting so a failed allocation leaves old entries valid.
    s.recent.push_front({key, backend, mode, result});
    while (s.recent.size() > s.maxEntries || s.stats.codeBytes > s.maxCodeBytes - bytes) {
        s.stats.codeBytes -= s.recent.back().accelerator.codeBytes();
        s.recent.pop_back();
        ++s.stats.evictions;
    }
    s.stats.codeBytes += bytes;
    s.stats.entries = s.recent.size();
    return result;
}

AcceleratorCacheStats AcceleratorCache::stats() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->stats;
}

void AcceleratorCache::clear() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->recent.clear();
    state_->stats = {};
}

} // namespace adjointforge
