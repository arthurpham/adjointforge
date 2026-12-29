#pragma once

#include <adjointforge/batch.hpp>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <intrin.h>
#endif

namespace adjointforge::detail {

// Keep a short handoff between back-to-back calls in user space. A PAUSE
// is a processor hint, never a synchronization operation. Fall back to the
// condition variable immediately on targets without this instruction.
template<class Ready>
inline bool shortWait(Ready ready) noexcept {
    for (unsigned i = 0; i < 512; ++i) {
        if (ready()) return true;
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
        _mm_pause();
#elif (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
        __builtin_ia32_pause();
#else
        break;
#endif
    }
    return false;
}

template<class Model, class Scratch, class Job>
struct WorkerPool {
    struct Dispatch {
        const Job& job;
        Index rows, width, parts, blocks, extra;
        bool split;
        // Only the remaining chunks compete for this counter. The
        // caller always owns chunk zero, including sparse color zero.
        alignas(64) std::atomic<Index> next;

        Dispatch(const Job& request, Index n, Index lanes, Index count, Index active)
            : job(request), rows(n), width(lanes), parts(count), blocks(n / lanes / count),
              extra(n / lanes % count), split(count != active), next(active) {}
    };

    struct alignas(64) Worker {
        Scratch scratch;
        Index begin = 0, end = 0;
        std::exception_ptr error;
        std::mutex mutex;
        std::condition_variable start;
        // A polling worker has exclusive access to a direct request.
        // For a pending wakeup the caller and the worker compete to
        // change pending to empty. Only the winner may use the scratch.
        enum class Signal : unsigned char { empty, direct, pending };
        std::atomic<Signal> ready{Signal::empty};
        bool sleeping = true; // guarded by mutex, including at thread startup
        Dispatch* request = nullptr;
        explicit Worker(Scratch w) : scratch(std::move(w)) {}

        // Each worker has a single publisher. A new request cannot arrive
        // until completion of the previous call. Null requests stop the pool.
        bool post(Dispatch* work) {
            bool wake;
            {
                std::lock_guard<std::mutex> lock(mutex);
                wake = sleeping;
                request = work;
                ready.store(wake ? Signal::pending : Signal::direct, std::memory_order_release);
            }
            if (wake) start.notify_one();
            return wake;
        }

        bool reclaim() noexcept {
            auto pending = Signal::pending;
            return ready.load(std::memory_order_relaxed) == pending &&
                   ready.compare_exchange_strong(pending, Signal::empty, std::memory_order_acquire);
        }

        Dispatch* take(bool poll) {
            // We cannot be marked sleeping in the polling path. If a
            // direct post races with parking, the exchange under the
            // lock consumes it before the worker can go to sleep.
            const auto sent = [&] { return ready.load(std::memory_order_acquire) == Signal::direct; };
            if (poll && shortWait(sent)) {
                ready.store(Signal::empty, std::memory_order_relaxed);
            } else {
                std::unique_lock<std::mutex> lock(mutex);
                sleeping = true;
                // A notification can outlive a dispatch the caller
                // reclaimed. Consult the current signal before reading
                // the request pointer, even on a delayed wakeup.
                while (ready.exchange(Signal::empty, std::memory_order_acquire) == Signal::empty)
                    start.wait(lock);
                sleeping = false;
            }
            return request;
        }
    };

    const Model model;
    const Index grain;
    std::deque<Worker> workers;
    std::vector<std::thread> threads;
    std::mutex calls, mutex;
    std::condition_variable complete;
    std::atomic<Index> remaining{0};

    template<class Create>
    WorkerPool(const Model& a, Index count, Index minimumRows, Create create)
        : model(a), grain(minimumRows) {
        if (!grain) throw std::invalid_argument("Rows per worker must be positive");
        if (!count) throw std::invalid_argument("At least one worker is required");
        // Prepare all workspaces before starting any thread. Keep their
        // addresses stable, including while unwinding partial construction.
        threads.reserve(count - 1);
        for (Index i = 0; i < count; ++i) workers.emplace_back(create(i));
        try {
            for (Index i = 1; i < count; ++i)
                threads.emplace_back([this, i] { loop(workers[i], i); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~WorkerPool() { stop(); }

    void stop() noexcept {
        for (Index i = 0; i < threads.size(); ++i) workers[i+1].post(nullptr);
        for (auto& thread : threads) thread.join();
    }

    void execute(Worker& worker, Dispatch& work, Index part) noexcept {
        worker.error = nullptr;
        try {
            do {
                // All full blocks are indivisible. Form offsets only from
                // products bounded by rows, including on 32-bit hosts.
                const auto begin = part * work.blocks + (std::min)(part, work.extra);
                const auto count = work.blocks + (part < work.extra);
                worker.begin = begin * work.width;
                worker.end = part + 1 == work.parts ? work.rows : (begin + count) * work.width;
                model.evaluateRange(worker.scratch, work.job, worker.begin, worker.end);
                if (!work.split) break;
                part = work.next.fetch_add(1, std::memory_order_relaxed);
            } while (part < work.parts);
        } catch (...) {
            // Earlier chunks have all been assigned. Let them finish to
            // establish the first failing row, even on a later worker.
            work.next.store(work.parts, std::memory_order_relaxed);
            worker.error = std::current_exception();
        }
    }

    void loop(Worker& worker, Index id) {
        bool poll = false;
        while (auto* work = worker.take(poll)) {
            execute(worker, *work, id);
            // The release sequence publishes all worker results to the
            // caller. No access to this dispatch is allowed afterwards.
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(mutex);
                complete.notify_one();
            }
            poll = true;
        }
    }

    // Callers hold the calls mutex through validation and result handling.
    // Wait for every partition before reporting any worker's error.
    const Worker* dispatch(const Job& job, Index rows, Index width) {
        const auto blocks = rows / width;
        const auto blocksPerWorker = 1 + (grain - 1) / width;
        const auto available = blocks / blocksPerWorker;
        const auto active = (std::min)(workers.size(), available);
        if (active <= 1) {
            model.evaluateRange(workers.front().scratch, job, 0, rows);
            return nullptr;
        }

        // Bound coordination cost and keep every chunk at least one grain.
        const auto parts = active * (std::min)(Index{8}, available / active);
        Dispatch work(job, rows, width, parts, active);
        remaining.store(active-1, std::memory_order_relaxed);
        bool hadSleepers = false;
        for (Index i = 1; i < active; ++i)
            if (workers[i].post(&work)) hadSleepers = true;
        execute(workers.front(), work, 0);
        const auto done = [&] { return remaining.load(std::memory_order_acquire) == 0; };
        // The caller finished its own work. Check the last worker
        // posted first. Reuse its original scratch and error record
        // so an unstarted chunk has exactly the same completion rules.
        if (hadSleepers && !done()) {
            for (Index i = active; i-- > 1;) {
                if (workers[i].reclaim()) {
                    execute(workers[i], work, i);
                    remaining.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
        }
        if (!shortWait(done)) {
            std::unique_lock<std::mutex> lock(mutex);
            complete.wait(lock, done);
        }

        const Worker* first = nullptr;
        for (Index i = 0; i < active; ++i) {
            const auto& w = workers[i];
            if (w.error && (!first || w.begin < first->begin)) first = &w;
        }
        return first;
    }

    void evaluate(const Job& job);
};

} // namespace adjointforge::detail
