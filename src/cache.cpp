#include <adjointforge/cache.hpp>
#include <list>
#include <mutex>
#include <variant>

namespace adjointforge {

struct AcceleratorCache::State {
    struct Entry {
        // The accelerator keeps this immutable program alive, preventing
        // address reuse for as long as the key is in the list.
        const detail::Program* program;
        Backend backend;
        Compilation mode;
        MathMode math;
        std::variant<Accelerator, HvpAccelerator, JvpAccelerator> plan;
    };

    const std::size_t maxEntries, maxCodeBytes;
    std::mutex mutex;
    std::list<Entry> recent;
    AcceleratorCacheStats stats;

    State(std::size_t entries, std::size_t bytes) : maxEntries(entries), maxCodeBytes(bytes) {}

    template<class Plan>
    Plan get(const Function& function, Backend backend, Compilation mode, MathMode math);
};

AcceleratorCache::AcceleratorCache(std::size_t maxEntries, std::size_t maxCodeBytes)
    : state_(std::make_unique<State>(maxEntries, maxCodeBytes)) {}
AcceleratorCache::~AcceleratorCache() = default;

template<class Plan>
Plan AcceleratorCache::State::get(const Function& f, Backend backend, Compilation mode, MathMode math) {
    // Serialize construction and lookup so concurrent cold requests share
    // generated code. The type of the stored plan is part of the key.
    std::lock_guard<std::mutex> lock(mutex);
    const auto* key = f.program_.get();
    for (auto it = recent.begin(); it != recent.end(); ++it) {
        if (it->program != key || it->backend != backend || it->mode != mode ||
            it->math != math) continue;
        if (const auto* plan = std::get_if<Plan>(&it->plan)) {
            recent.splice(recent.begin(), recent, it);
            ++stats.hits;
            return *plan;
        }
    }
    ++stats.misses;
    Plan result(f, backend, mode, math);
    const auto bytes = result.codeBytes();
    if (!maxEntries || bytes > maxCodeBytes) return result;

    // Insert before evicting so a failed allocation leaves old entries valid.
    recent.push_front({key, backend, mode, math, result});
    while (recent.size() > maxEntries || stats.codeBytes > maxCodeBytes - bytes) {
        stats.codeBytes -= std::visit([](const auto& plan) { return plan.codeBytes(); },
                                      recent.back().plan);
        recent.pop_back();
        ++stats.evictions;
    }
    stats.codeBytes += bytes;
    stats.entries = recent.size();
    return result;
}

Accelerator AcceleratorCache::get(const Function& f, Backend backend, Compilation mode) {
    return get(f, backend, mode, MathMode::standard);
}

Accelerator AcceleratorCache::get(const Function& f, Backend backend, Compilation mode, MathMode math) {
    return state_->get<Accelerator>(f, backend, mode, math);
}

JvpAccelerator AcceleratorCache::getJvp(const Function& f, Backend backend, Compilation mode) {
    return getJvp(f, backend, mode, MathMode::standard);
}

JvpAccelerator AcceleratorCache::getJvp(const Function& f, Backend backend, Compilation mode, MathMode math) {
    return state_->get<JvpAccelerator>(f, backend, mode, math);
}

HvpAccelerator AcceleratorCache::getHvp(const Function& f, Backend backend, Compilation mode) {
    return getHvp(f, backend, mode, MathMode::standard);
}

HvpAccelerator AcceleratorCache::getHvp(const Function& f, Backend backend, Compilation mode, MathMode math) {
    return state_->get<HvpAccelerator>(f, backend, mode, math);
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
