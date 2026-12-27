#include <adjointforge/parallel.hpp>
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>

namespace adjointforge {
namespace detail {

struct ParallelState {
    using Job = BatchRequest;
    struct Worker {
        BatchWorkspace scratch;
        Index begin = 0, end = 0;
        std::exception_ptr error;
        bool ready = false;
        explicit Worker(BatchWorkspace w) : scratch(std::move(w)) {}
    };

    const Accelerator model;
    const Index grain;
    std::vector<Worker> workers;
    std::vector<std::thread> threads;
    std::mutex calls, mutex;
    std::condition_variable start, complete;
    bool stopping = false;
    const Job* current = nullptr;
    Index remaining = 0;

    ParallelState(const Accelerator& a, Index count, WorkspaceMode mode, Index minimumRows)
        : model(a), grain(minimumRows) {
        if (!grain) throw std::invalid_argument("Rows per worker must be positive");
        if (!count) throw std::invalid_argument("At least one worker is required");
        // Prepare all workspaces before starting any thread. Keep their
        // addresses stable, including while unwinding partial construction.
        workers.reserve(count);
        threads.reserve(count - 1);
        for (Index i = 0; i < count; ++i) workers.emplace_back(model.createWorkspace(mode));
        try {
            for (Index i = 1; i < count; ++i)
                threads.emplace_back([this, i] { loop(workers[i]); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~ParallelState() { stop(); }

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

    void evaluate(const Job& job) {
        std::lock_guard<std::mutex> call(calls);
        model.validate(workers.front().scratch, job);
        const auto rows = job.batch.rows;
        const auto width = model.width();
        const auto blocks = rows / width;
        // Round the requested grain up to a whole vector without adding
        // width - 1 to an arbitrary size_t supplied by the caller.
        const auto blocksPerWorker = 1 + (grain - 1) / width;
        const auto active = (std::min)(workers.size(), blocks / blocksPerWorker);
        if (active <= 1) {
            model.evaluateRange(workers.front().scratch, job, 0, rows);
            return;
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

        // All writes have stopped. The failing partition already invalidated
        // its own suffix. Clear all later partitions, even those that succeeded.
        for (Index i = 0; i < active; ++i) {
            const auto& w = workers[i];
            if (!w.error) continue;
            const auto invalidate = [&](BufferView buffer) {
                const auto offset = w.end * (buffer.size / rows);
                if (offset < buffer.size)
                    std::fill_n(buffer.data + offset, buffer.size - offset,
                                std::numeric_limits<double>::quiet_NaN());
            };
            invalidate(job.batch.values);
            if (job.gradients) invalidate(*job.gradients);
            std::rethrow_exception(w.error);
        }
    }
};

} // namespace detail

ParallelEvaluator::ParallelEvaluator(const Accelerator& model, std::size_t workers,
                                     WorkspaceMode mode, std::size_t minimumRowsPerWorker)
    : state_(std::make_unique<detail::ParallelState>(model, workers, mode, minimumRowsPerWorker)) {}
ParallelEvaluator::~ParallelEvaluator() = default;
ParallelEvaluator::ParallelEvaluator(ParallelEvaluator&&) noexcept = default;
ParallelEvaluator& ParallelEvaluator::operator=(ParallelEvaluator&&) noexcept = default;

std::size_t ParallelEvaluator::workers() const noexcept {
    return state_ ? state_->workers.size() : 0;
}

void ParallelEvaluator::evaluate(const std::vector<double>& inputs, std::size_t rows,
                                 std::vector<double>& values, std::vector<double>* gradients,
                                 std::size_t output) {
    run(detail::vectorBatch(inputs, rows, values, gradients, output));
}

void ParallelEvaluator::evaluateVjp(const std::vector<double>& inputs, std::size_t rows,
                                    std::vector<double>& values, const std::vector<double>& seeds,
                                    std::vector<double>& gradients) {
    run(detail::vectorBatch(inputs, rows, values, &gradients, 0, &seeds));
}

void ParallelEvaluator::evaluate(BatchView batch) {
    run({batch, std::nullopt, 0});
}

void ParallelEvaluator::evaluate(BatchView batch, BufferView gradients, std::size_t output) {
    run({batch, gradients, output});
}

void ParallelEvaluator::evaluateVjp(BatchView batch, ConstBufferView seeds, BufferView gradients) {
    run({batch, gradients, 0, seeds});
}

void ParallelEvaluator::run(const detail::BatchRequest& job) {
    if (!state_) throw std::logic_error("Moved parallel evaluator");
    state_->evaluate(job);
}

} // namespace adjointforge
