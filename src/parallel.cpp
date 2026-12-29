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

    void evaluate(const Job& job) {
        std::lock_guard<std::mutex> call(calls);
        model.validate(workers.front().scratch, job);
        const auto rows = job.batch.rows;
        const auto* failed = dispatch(job, rows, model.width());
        if (!failed) return;

        // The failing partition already invalidated its own suffix. Clear
        // all later partitions, even those that succeeded.
        const auto invalidate = [&](BufferView buffer) {
            const auto offset = failed->end * (buffer.size / rows);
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
        std::rethrow_exception(failed->error);
    }
};

// Type erase only the dispatch of a complete batch. Each pool still
// owns one concrete plan and a fixed set of its matching workspaces.
template<class Job>
struct RowState {
    using Request = Job;
    const Index count;
    const std::uint64_t bytes;
    RowState(Index workers, std::uint64_t perWorker)
        : count(workers), bytes(total(workers, perWorker)) {}
    virtual ~RowState() = default;
    virtual void evaluate(const Job&) = 0;

    static std::uint64_t total(Index workers, std::uint64_t perWorker) {
        if (workers && perWorker > (std::numeric_limits<std::uint64_t>::max)()/workers)
            throw std::length_error("Parallel workspace size overflow");
        return workers * perWorker;
    }
};

struct ParallelState : RowState<BatchRequest> { using RowState::RowState; };
struct ParallelHvpState : RowState<HvpRequest> { using RowState::RowState; };
struct ParallelJvpState : RowState<JvpRequest> { using RowState::RowState; };

template<class State, class Model, class Scratch>
struct PreparedPool final : State {
    using Job = typename State::Request;
    WorkerPool<Model, Scratch, Job> pool;

    template<class Create>
    PreparedPool(const Model& model, Index workers, Index minimum, std::uint64_t perWorker, Create create)
        : State(workers, perWorker), pool(model, workers, minimum, create) {}

    void evaluate(const Job& job) override { pool.evaluate(job); }
};

template<class State, class Model, class Create>
std::unique_ptr<State> makePool(const Model& model, Index workers, Index minimum,
                                std::uint64_t perWorker, Create create) {
    using Scratch = decltype(create(Index{}));
    return std::make_unique<PreparedPool<State, Model, Scratch>>(model, workers, minimum, perWorker, create);
}

struct ParallelSparseState {
    using Buffer = std::vector<double>;
    const Index count;
    const std::uint64_t bytes;

    static std::uint64_t total(Index workers, Index grain, std::uint64_t first, std::uint64_t extra) {
        if (!workers || !grain) throw std::invalid_argument("Workers and sweeps must be positive");
        if (extra && workers - 1 > ((std::numeric_limits<std::uint64_t>::max)() - first) / extra)
            throw std::length_error("Sparse pool workspace exceeds capacity");
        return first + (workers - 1)*extra;
    }

    ParallelSparseState(Index workers, Index grain, std::uint64_t first, std::uint64_t extra)
        : count(workers), bytes(total(workers, grain, first, extra)) {}
    virtual ~ParallelSparseState() = default;
    virtual void evaluate(const Buffer&, Buffer&, Buffer&) = 0;
};

struct FullSparseState final : ParallelSparseState {
    struct Request {
        const Buffer& primal;
        Buffer& callerAdjoints;
        Buffer& entries;
    };

    struct Sweeps {
        SparseJacobian plan;

        void evaluateRange(Buffer& scratch, const Request& job, Index begin, Index end) const {
            // The first partition runs on the caller in its scalar workspace.
            auto& adjoints = begin == 0 ? job.callerAdjoints : scratch;
            plan.reverseRange(job.primal, adjoints, job.entries, begin, end);
        }
    };

    // Keep the caller's workspace alive until all threads have joined.
    SparseJacobianWorkspace workspace;
    WorkerPool<Sweeps, Buffer, Request> pool;

    FullSparseState(const SparseJacobian& plan, Index workers, Index grain)
        : ParallelSparseState(workers, grain, plan.workspaceBytes(), plan.workspaceBytes()/2),
          workspace(plan.createWorkspace()), pool(Sweeps{plan}, workers, grain, [&](Index i) {
              return Buffer(i == 0 ? 0 : plan.plan_->function.nodeCount());
          }) {}

    void evaluate(const Buffer& inputs, Buffer& values, Buffer& entries) override {
        std::lock_guard<std::mutex> call(pool.calls);
        const auto& plan = pool.model.plan;
        plan.replay(workspace, inputs, values, entries, [&](const Buffer& primal, Buffer& adjoints) {
            const Request job{primal, adjoints, entries};
            if (const auto* failed = pool.dispatch(job, plan.sweeps(), 1))
                std::rethrow_exception(failed->error);
        });
    }
};

struct CheckpointSparseState final : ParallelSparseState {
    struct Scratch {
        Buffer live, local;
    };
    struct Request {
        const CheckpointWorkspace& boundaries;
        const double* inputs;
        Buffer& entries;
        Buffer& callerLive;
        double* callerLocal;
    };
    struct Sweeps {
        SparseJacobian plan;
        CheckpointPlan checkpoint;

        void evaluateRange(Scratch& scratch, const Request& job, Index begin, Index end) const {
            auto& live = begin ? scratch.live : job.callerLive;
            // A single block remains read-only. For several blocks the
            // caller owns the last resident one and all others recompute.
            auto* local = begin && checkpoint.blockCount() > 1 ? scratch.local.data() : job.callerLocal;
            plan.checkpointRange(checkpoint, job.boundaries, job.inputs, live, local, job.entries,
                                 begin, end);
        }
    };

    CheckpointWorkspace workspace;
    WorkerPool<Sweeps, Scratch, Request> pool;

    static Index localSize(const CheckpointPlan& c) {
        return c.blockCount() > 1 ? c.blockSize() : 0;
    }
    static std::uint64_t extraBytes(const SparseJacobian& plan, const CheckpointPlan& c) {
        plan.requireCompatible(c);
        return c.valuePlan().workspaceBytes() + localSize(c)*sizeof(double);
    }

    CheckpointSparseState(const SparseJacobian& plan, const CheckpointPlan& c,
                          Index workers, Index grain)
        : ParallelSparseState(workers, grain, c.workspaceBytes(), extraBytes(plan, c)),
          workspace(c.createWorkspace()), pool(Sweeps{plan, c}, workers, grain, [&](Index i) {
              if (!i) return Scratch{};
              const auto slots = static_cast<Index>(c.valuePlan().workspaceBytes()/sizeof(double));
              return Scratch{Buffer(slots), Buffer(localSize(c))};
          }) {}

    void evaluate(const Buffer& inputs, Buffer& values, Buffer& entries) override {
        std::lock_guard<std::mutex> call(pool.calls);
        const auto& model = pool.model;
        model.plan.replay(model.checkpoint, workspace, inputs, values, entries,
                          [&](Buffer& live, double* local) {
            const Request job{workspace, inputs.data(), entries, live, local};
            if (const auto* failed = pool.dispatch(job, model.plan.sweeps(), 1))
                std::rethrow_exception(failed->error);
        });
    }
};

} // namespace detail

ParallelEvaluator::ParallelEvaluator(const Accelerator& model, std::size_t workers,
                                     WorkspaceMode mode, std::size_t minimumRowsPerWorker)
    : state_(detail::makePool<detail::ParallelState>(model, workers, minimumRowsPerWorker,
          model.workspaceBytes(mode), [&](std::size_t) { return model.createWorkspace(mode); })) {}
ParallelEvaluator::ParallelEvaluator(const ValuePlan& model, std::size_t workers,
                                     std::size_t minimumRowsPerWorker)
    : state_(detail::makePool<detail::ParallelState>(model, workers, minimumRowsPerWorker,
          model.workspaceBytes(), [&](std::size_t) { return model.createWorkspace(); })) {}
ParallelEvaluator::ParallelEvaluator(const CheckpointPlan& model, std::size_t workers,
                                     std::size_t minimumRowsPerWorker)
    : state_(detail::makePool<detail::ParallelState>(model, workers, minimumRowsPerWorker,
          model.workspaceBytes(), [&](std::size_t) { return model.createWorkspace(); })) {}
ParallelEvaluator::~ParallelEvaluator() = default;
ParallelEvaluator::ParallelEvaluator(ParallelEvaluator&&) noexcept = default;
ParallelEvaluator& ParallelEvaluator::operator=(ParallelEvaluator&&) noexcept = default;

std::size_t ParallelEvaluator::workers() const noexcept {
    return state_ ? state_->count : 0;
}

std::uint64_t ParallelEvaluator::workspaceBytes() const noexcept {
    return state_ ? state_->bytes : 0;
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
    : state_(detail::makePool<detail::ParallelHvpState>(model, workers, minimumRowsPerWorker,
          model.workspaceBytes(), [&](std::size_t) { return model.createWorkspace(); })) {}
ParallelHvpEvaluator::ParallelHvpEvaluator(const CheckpointPlan& model, std::size_t workers,
                                           std::size_t minimumRowsPerWorker)
    : state_(detail::makePool<detail::ParallelHvpState>(model, workers, minimumRowsPerWorker,
          model.hvpWorkspaceBytes(), [&](std::size_t) { return model.createHvpWorkspace(); })) {}
ParallelHvpEvaluator::~ParallelHvpEvaluator() = default;
ParallelHvpEvaluator::ParallelHvpEvaluator(ParallelHvpEvaluator&&) noexcept = default;
ParallelHvpEvaluator& ParallelHvpEvaluator::operator=(ParallelHvpEvaluator&&) noexcept = default;

std::size_t ParallelHvpEvaluator::workers() const noexcept {
    return state_ ? state_->count : 0;
}

std::uint64_t ParallelHvpEvaluator::workspaceBytes() const noexcept {
    return state_ ? state_->bytes : 0;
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
    : state_(detail::makePool<detail::ParallelJvpState>(model, workers, minimumRowsPerWorker,
          model.workspaceBytes(), [&](std::size_t) { return model.createWorkspace(); })) {}
ParallelJvpEvaluator::ParallelJvpEvaluator(const ValuePlan& model, std::size_t workers,
                                           std::size_t minimumRowsPerWorker)
    : state_(detail::makePool<detail::ParallelJvpState>(model, workers, minimumRowsPerWorker,
          model.jvpWorkspaceBytes(), [&](std::size_t) { return model.createJvpWorkspace(); })) {}
ParallelJvpEvaluator::~ParallelJvpEvaluator() = default;
ParallelJvpEvaluator::ParallelJvpEvaluator(ParallelJvpEvaluator&&) noexcept = default;
ParallelJvpEvaluator& ParallelJvpEvaluator::operator=(ParallelJvpEvaluator&&) noexcept = default;

std::size_t ParallelJvpEvaluator::workers() const noexcept {
    return state_ ? state_->count : 0;
}

std::uint64_t ParallelJvpEvaluator::workspaceBytes() const noexcept {
    return state_ ? state_->bytes : 0;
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

ParallelSparseJacobian::ParallelSparseJacobian(const SparseJacobian& plan, std::size_t workers,
                                               std::size_t minimumSweepsPerWorker)
    : state_(std::make_unique<detail::FullSparseState>(plan, workers, minimumSweepsPerWorker)) {}
ParallelSparseJacobian::ParallelSparseJacobian(const SparseJacobian& plan,
                                               const CheckpointPlan& checkpoint,
                                               std::size_t workers, std::size_t minimumSweepsPerWorker)
    : state_(std::make_unique<detail::CheckpointSparseState>(
          plan, checkpoint, workers, minimumSweepsPerWorker)) {}
ParallelSparseJacobian::~ParallelSparseJacobian() = default;
ParallelSparseJacobian::ParallelSparseJacobian(ParallelSparseJacobian&&) noexcept = default;
ParallelSparseJacobian& ParallelSparseJacobian::operator=(ParallelSparseJacobian&&) noexcept = default;

std::size_t ParallelSparseJacobian::workers() const noexcept {
    return state_ ? state_->count : 0;
}

std::uint64_t ParallelSparseJacobian::workspaceBytes() const noexcept {
    return state_ ? state_->bytes : 0;
}

void ParallelSparseJacobian::evaluate(const std::vector<double>& inputs, std::vector<double>& values,
                                      std::vector<double>& entries) {
    if (!state_) throw std::logic_error("Moved parallel sparse Jacobian");
    state_->evaluate(inputs, values, entries);
}

} // namespace adjointforge
