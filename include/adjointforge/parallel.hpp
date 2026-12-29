#pragma once

#include "hvp.hpp"
#include "checkpoint.hpp"
#include "jvp.hpp"
#include "sparse.hpp"

namespace adjointforge {
namespace detail { struct ParallelSparseState; }

// A fixed number of execution streams, including the calling thread.
// Calls on one pool are serialized. Independent pools may share the same
// immutable accelerator and generated code.
class ParallelEvaluator {
    std::unique_ptr<detail::ParallelState> state_;
    void run(const detail::BatchRequest& job);
public:
    ParallelEvaluator(const Accelerator& accelerator, std::size_t workers,
                      WorkspaceMode mode = WorkspaceMode::valuesAndGradients,
                      std::size_t minimumRowsPerWorker = 256);
    // Compact and checkpointed plans distribute whole scalar rows.
    ParallelEvaluator(const ValuePlan& model, std::size_t workers,
                      std::size_t minimumRowsPerWorker = 1);
    ParallelEvaluator(const CheckpointPlan& model, std::size_t workers,
                      std::size_t minimumRowsPerWorker = 1);
    ~ParallelEvaluator();
    ParallelEvaluator(const ParallelEvaluator&) = delete;
    ParallelEvaluator& operator=(const ParallelEvaluator&) = delete;
    ParallelEvaluator(ParallelEvaluator&&) noexcept;
    ParallelEvaluator& operator=(ParallelEvaluator&&) noexcept;

    std::size_t workers() const noexcept;
    std::uint64_t workspaceBytes() const noexcept;
    void evaluate(BatchView batch);
    void evaluate(BatchView batch, BufferView gradients, std::size_t output = 0);
    void evaluateVjp(BatchView batch, ConstBufferView seeds, BufferView gradients);

    void evaluate(const std::vector<double>& inputs, std::size_t rows,
                  std::vector<double>& values, std::vector<double>* gradients = nullptr,
                  std::size_t output = 0);
    void evaluateVjp(const std::vector<double>& inputs, std::size_t rows,
                     std::vector<double>& values, const std::vector<double>& seeds,
                     std::vector<double>& gradients);
};

namespace detail { struct ParallelHvpState; }

// A reusable pool for independent second-order scenarios. Each worker
// owns an HVP workspace. All workers share the prepared accelerator.
class ParallelHvpEvaluator {
    std::unique_ptr<detail::ParallelHvpState> state_;
    void run(const detail::HvpRequest& job);
public:
    ParallelHvpEvaluator(const HvpAccelerator& accelerator, std::size_t workers,
                         std::size_t minimumRowsPerWorker = 256);
    ParallelHvpEvaluator(const CheckpointPlan& model, std::size_t workers,
                         std::size_t minimumRowsPerWorker = 1);
    ~ParallelHvpEvaluator();
    ParallelHvpEvaluator(const ParallelHvpEvaluator&) = delete;
    ParallelHvpEvaluator& operator=(const ParallelHvpEvaluator&) = delete;
    ParallelHvpEvaluator(ParallelHvpEvaluator&&) noexcept;
    ParallelHvpEvaluator& operator=(ParallelHvpEvaluator&&) noexcept;

    std::size_t workers() const noexcept;
    std::uint64_t workspaceBytes() const noexcept;
    void evaluate(BatchView batch, ConstBufferView directions, BufferView gradients,
                  BufferView products, std::size_t output = 0);
    void evaluate(const std::vector<double>& inputs, const std::vector<double>& directions,
                  std::size_t rows, std::vector<double>& values,
                  std::vector<double>& gradients, std::vector<double>& products,
                  std::size_t output = 0);
};

namespace detail { struct ParallelJvpState; }

// Split forward-mode scenarios among persistent workers, including the caller.
class ParallelJvpEvaluator {
    std::unique_ptr<detail::ParallelJvpState> state_;
    void run(const detail::JvpRequest& job);
public:
    ParallelJvpEvaluator(const JvpAccelerator& accelerator, std::size_t workers,
                         std::size_t minimumRowsPerWorker = 256);
    ParallelJvpEvaluator(const ValuePlan& model, std::size_t workers,
                         std::size_t minimumRowsPerWorker = 1);
    ~ParallelJvpEvaluator();
    ParallelJvpEvaluator(const ParallelJvpEvaluator&) = delete;
    ParallelJvpEvaluator& operator=(const ParallelJvpEvaluator&) = delete;
    ParallelJvpEvaluator(ParallelJvpEvaluator&&) noexcept;
    ParallelJvpEvaluator& operator=(ParallelJvpEvaluator&&) noexcept;

    std::size_t workers() const noexcept;
    std::uint64_t workspaceBytes() const noexcept;
    void evaluate(BatchView batch, ConstBufferView directions, BufferView tangents);
    void evaluate(const std::vector<double>& inputs, const std::vector<double>& directions,
                  std::size_t rows, std::vector<double>& values, std::vector<double>& tangents);
};

// Split the reverse sweeps of one sparse Jacobian across persistent workers.
// One forward pass supplies shared read-only values for all sweeps.
class ParallelSparseJacobian {
    std::unique_ptr<detail::ParallelSparseState> state_;
public:
    ParallelSparseJacobian(const SparseJacobian& plan, std::size_t workers,
                           std::size_t minimumSweepsPerWorker = 1);
    ParallelSparseJacobian(const SparseJacobian& plan, const CheckpointPlan& checkpoint,
                           std::size_t workers, std::size_t minimumSweepsPerWorker = 1);
    ~ParallelSparseJacobian();
    ParallelSparseJacobian(const ParallelSparseJacobian&) = delete;
    ParallelSparseJacobian& operator=(const ParallelSparseJacobian&) = delete;
    ParallelSparseJacobian(ParallelSparseJacobian&&) noexcept;
    ParallelSparseJacobian& operator=(ParallelSparseJacobian&&) noexcept;

    std::size_t workers() const noexcept;
    std::uint64_t workspaceBytes() const noexcept;
    void evaluate(const std::vector<double>& inputs, std::vector<double>& values,
                  std::vector<double>& entries);
};

} // namespace adjointforge
