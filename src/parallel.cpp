#include <adjointforge/parallel.hpp>
#include "hvp_request.hpp"
#include "jvp_request.hpp"
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>

namespace adjointforge {
namespace detail {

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
        for (Index i = 0; i < count; ++i) workers.emplace_back(create());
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
            if constexpr (std::is_same_v<Job, BatchRequest>) {
                if (job.gradients) invalidate(*job.gradients);
            } else if constexpr (std::is_same_v<Job, JvpRequest>) {
                invalidate(job.tangents);
            } else {
                invalidate(job.gradients);
                invalidate(job.products);
            }
            std::rethrow_exception(w.error);
        }
    }
};

struct ParallelState : WorkerPool<Accelerator, BatchWorkspace, BatchRequest> {
    ParallelState(const Accelerator& a, Index count, WorkspaceMode mode, Index minimumRows)
        : WorkerPool(a, count, minimumRows, [&] { return a.createWorkspace(mode); }) {}
};

struct ParallelHvpState : WorkerPool<HvpAccelerator, HvpWorkspace, HvpRequest> {
    ParallelHvpState(const HvpAccelerator& a, Index count, Index minimumRows)
        : WorkerPool(a, count, minimumRows, [&] { return a.createWorkspace(); }) {}
};

struct ParallelJvpState : WorkerPool<JvpAccelerator, JvpWorkspace, JvpRequest> {
    ParallelJvpState(const JvpAccelerator& a, Index count, Index minimumRows)
        : WorkerPool(a, count, minimumRows, [&] { return a.createWorkspace(); }) {}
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

ParallelHvpEvaluator::ParallelHvpEvaluator(const HvpAccelerator& model, std::size_t workers,
                                           std::size_t minimumRowsPerWorker)
    : state_(std::make_unique<detail::ParallelHvpState>(model, workers, minimumRowsPerWorker)) {}
ParallelHvpEvaluator::~ParallelHvpEvaluator() = default;
ParallelHvpEvaluator::ParallelHvpEvaluator(ParallelHvpEvaluator&&) noexcept = default;
ParallelHvpEvaluator& ParallelHvpEvaluator::operator=(ParallelHvpEvaluator&&) noexcept = default;

std::size_t ParallelHvpEvaluator::workers() const noexcept {
    return state_ ? state_->workers.size() : 0;
}

void ParallelHvpEvaluator::evaluate(const std::vector<double>& inputs,
                                    const std::vector<double>& directions, std::size_t rows,
                                    std::vector<double>& values, std::vector<double>& gradients,
                                    std::vector<double>& products, std::size_t output) {
    run(detail::vectorHvp(inputs, directions, rows, values, gradients, products, output));
}

void ParallelHvpEvaluator::evaluate(BatchView batch, ConstBufferView directions,
                                    BufferView gradients, BufferView products, std::size_t output) {
    run({batch, directions, gradients, products, output});
}

void ParallelHvpEvaluator::run(const detail::HvpRequest& job) {
    if (!state_) throw std::logic_error("Moved parallel HVP evaluator");
    state_->evaluate(job);
}

ParallelJvpEvaluator::ParallelJvpEvaluator(const JvpAccelerator& model, std::size_t workers,
                                           std::size_t minimumRowsPerWorker)
    : state_(std::make_unique<detail::ParallelJvpState>(model, workers, minimumRowsPerWorker)) {}
ParallelJvpEvaluator::~ParallelJvpEvaluator() = default;
ParallelJvpEvaluator::ParallelJvpEvaluator(ParallelJvpEvaluator&&) noexcept = default;
ParallelJvpEvaluator& ParallelJvpEvaluator::operator=(ParallelJvpEvaluator&&) noexcept = default;

std::size_t ParallelJvpEvaluator::workers() const noexcept {
    return state_ ? state_->workers.size() : 0;
}

void ParallelJvpEvaluator::evaluate(const std::vector<double>& inputs,
                                    const std::vector<double>& directions, std::size_t rows,
                                    std::vector<double>& values, std::vector<double>& tangents) {
    run(detail::vectorJvp(inputs, directions, rows, values, tangents));
}

void ParallelJvpEvaluator::evaluate(BatchView batch, ConstBufferView directions, BufferView tangents) {
    run({batch, directions, tangents});
}

void ParallelJvpEvaluator::run(const detail::JvpRequest& job) {
    if (!state_) throw std::logic_error("Moved parallel JVP evaluator");
    state_->evaluate(job);
}

} // namespace adjointforge
