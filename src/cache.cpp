#include <adjointforge/cache.hpp>
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <iterator>
#include <list>
#include <mutex>
#include <optional>
#include <type_traits>
#include <variant>

namespace adjointforge {

struct AcceleratorCache::State {
    using Handle = std::variant<Accelerator, HvpAccelerator, JvpAccelerator>;
    enum class Kind { first, hvp, jvp };

    struct Key {
        // A caller or a resident handle keeps the program alive throughout
        // a build or lookup, preventing reuse of this address.
        const detail::Program* program;
        Backend backend;
        Compilation mode;
        MathMode math;
        Kind kind;
        bool operator==(const Key& k) const noexcept {
            return program == k.program && backend == k.backend && mode == k.mode &&
                   math == k.math && kind == k.kind;
        }
    };
    struct Entry {
        Key key;
        Handle plan;
    };
    struct Build {
        Key key;
        std::condition_variable done;
        bool ready = false;
        std::uint64_t followers = 0;
        std::optional<Handle> result;
        std::exception_ptr failure;

        explicit Build(Key k) : key(k) {}

        template<class Plan>
        Plan take() const {
            if (failure) std::rethrow_exception(failure);
            return std::get<Plan>(*result);
        }
    };

    const std::size_t maxEntries, maxCodeBytes;
    std::mutex mutex;
    std::list<Entry> recent;
    std::vector<std::shared_ptr<Build>> building;
    AcceleratorCacheStats stats;

    State(std::size_t entries, std::size_t bytes) : maxEntries(entries), maxCodeBytes(bytes) {}

    template<class Plan>
    Plan get(const Function& function, Backend backend, Compilation mode, MathMode math);

    template<class Plan>
    Plan prepare(const Function& f, const Key& key, std::unique_lock<std::mutex>& lock);

    // Allocate the entry before taking the lock. Reuse its now-empty
    // list to release evictions (including user captures) after unlocking.
    void publish(const std::shared_ptr<Build>& task, std::list<Entry>& entry, std::size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = std::find(building.begin(), building.end(), task);
        // A concurrent clear detaches the old request. Its callers still
        // receive the result, but it must not repopulate the cleared cache.
        if (it != building.end()) {
            building.erase(it);
            ++stats.misses;
            if (task->failure) stats.misses += task->followers;
            else stats.hits += task->followers;
            if (!entry.empty()) {
                recent.splice(recent.begin(), entry);
                while (recent.size() > maxEntries || stats.codeBytes > maxCodeBytes - bytes) {
                    const auto last = std::prev(recent.end());
                    stats.codeBytes -= std::visit([](const auto& plan) { return plan.codeBytes(); },
                                                  last->plan);
                    entry.splice(entry.end(), recent, last);
                    ++stats.evictions;
                }
                stats.codeBytes += bytes;
                stats.entries = recent.size();
            }
        }
        task->ready = true;
    }
};

AcceleratorCache::AcceleratorCache(std::size_t maxEntries, std::size_t maxCodeBytes)
    : state_(std::make_unique<State>(maxEntries, maxCodeBytes)) {}
AcceleratorCache::~AcceleratorCache() = default;

template<class Plan>
Plan AcceleratorCache::State::get(const Function& f, Backend backend, Compilation mode, MathMode math) {
    constexpr auto kind = std::is_same_v<Plan, Accelerator> ? Kind::first :
                          std::is_same_v<Plan, HvpAccelerator> ? Kind::hvp : Kind::jvp;
    const Key key{f.program_.get(), backend, mode, math, kind};
    std::unique_lock<std::mutex> lock(mutex);
    for (auto it = recent.begin(); it != recent.end(); ++it) {
        if (!(it->key == key)) continue;
        if (it != recent.begin()) recent.splice(recent.begin(), recent, it);
        ++stats.hits;
        return std::get<Plan>(recent.front().plan);
    }

    return prepare<Plan>(f, key, lock);
}

template<class Plan>
Plan AcceleratorCache::State::prepare(const Function& f, const Key& key,
                                      std::unique_lock<std::mutex>& lock) {
    std::shared_ptr<Build> task;
    for (const auto& pending : building) {
        if (pending->key == key) {
            task = pending;
            break;
        }
    }
    if (task) {
        ++task->followers;
        task->done.wait(lock, [&] { return task->ready; });
        lock.unlock();
        return task->take<Plan>();
    }

    std::list<Entry> entry;
    task = std::make_shared<Build>(key);
    building.push_back(task);
    lock.unlock();

    // Only the creator writes result and failure. Followers read them
    // after observing ready under the mutex, even on a failed allocation.
    std::size_t bytes = 0;
    try {
        task->result.emplace(std::in_place_type<Plan>, f, key.backend, key.mode, key.math);
        bytes = std::get<Plan>(*task->result).codeBytes();
        if (maxEntries && bytes <= maxCodeBytes) entry.push_back({key, *task->result});
    } catch (...) {
        task->failure = std::current_exception();
    }
    publish(task, entry, bytes);
    task->done.notify_all();
    return task->take<Plan>();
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
    std::list<State::Entry> retired;
    std::lock_guard<std::mutex> lock(state_->mutex);
    retired.swap(state_->recent);
    state_->building.clear();
    state_->stats = {};
}

} // namespace adjointforge
