#pragma once

#include <adjointforge/batch.hpp>
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace adjointforge::detail {

template<class Model, class Scratch, class Job>
struct WorkerPool {
    struct Worker {
        Scratch scratch;
        Index begin = 0, end = 0;
        std::exception_ptr error;
        bool ready = false;
        explicit Worker(Scratch w) : scratch(std::move(w)) {}
    };

    const Model model;
    const Index grain;
    std::vector<Worker> workers;
    std::vector<std::thread> threads;
    std::mutex calls, mutex;
    std::condition_variable start, complete;
    bool stopping = false;
    const Job* current = nullptr;
    Index remaining = 0;

    template<class Create>
    WorkerPool(const Model& a, Index count, Index minimumRows, Create create)
        : model(a), grain(minimumRows) {
        if (!grain) throw std::invalid_argument("Rows per worker must be positive");
        if (!count) throw std::invalid_argument("At least one worker is required");
        // Prepare all workspaces before starting any thread. Keep their
        // addresses stable, including while unwinding partial construction.
        workers.reserve(count);
        threads.reserve(count - 1);
        for (Index i = 0; i < count; ++i) workers.emplace_back(create(i));
        try {
            for (Index i = 1; i < count; ++i)
                threads.emplace_back([this, i] { loop(workers[i]); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~WorkerPool() { stop(); }

    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        start.notify_all();
        for (auto& thread : threads) thread.join();
    }

    void execute(Worker& worker, const Job& job) noexcept {
        worker.error = nullptr;
        try {
            model.evaluateRange(worker.scratch, job, worker.begin, worker.end);
        } catch (...) {
            worker.error = std::current_exception();
        }
    }

    void loop(Worker& worker) {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            start.wait(lock, [&] { return stopping || worker.ready; });
            if (stopping) return;
            worker.ready = false;
            const Job& job = *current;
            lock.unlock();
            execute(worker, job);
            lock.lock();
            if (--remaining == 0) complete.notify_one();
        }
    }

    // Callers hold the calls mutex through validation and result handling.
    // Wait for every partition before reporting any worker's error.
    const Worker* dispatch(const Job& job, Index rows, Index width) {
        const auto blocks = rows / width;
        // Round the requested grain up to a whole vector without adding
        // width - 1 to an arbitrary size_t supplied by the caller.
        const auto blocksPerWorker = 1 + (grain - 1) / width;
        const auto active = (std::min)(workers.size(), blocks / blocksPerWorker);
        if (active <= 1) {
            model.evaluateRange(workers.front().scratch, job, 0, rows);
            return nullptr;
        }

        // Divide whole SIMD blocks, leaving at most one scalar tail. Avoid
        // multiplying rows by a worker index, which could overflow on Win32.
        {
            std::lock_guard<std::mutex> lock(mutex);
            current = &job;
            remaining = active - 1;
            Index begin = 0;
            for (Index i = 0; i < active; ++i) {
                auto& w = workers[i];
                const auto count = blocks / active + (i < blocks % active ? 1u : 0u);
                w.begin = begin;
                w.end = i + 1 == active ? rows : begin + count * width;
                w.ready = i != 0;
                begin = w.end;
            }
        }
        start.notify_all();
        execute(workers.front(), job);
        {
            std::unique_lock<std::mutex> lock(mutex);
            complete.wait(lock, [&] { return remaining == 0; });
            current = nullptr;
        }

        for (Index i = 0; i < active; ++i)
            if (workers[i].error) return &workers[i];
        return nullptr;
    }

    void evaluate(const Job& job);
};

} // namespace adjointforge::detail
