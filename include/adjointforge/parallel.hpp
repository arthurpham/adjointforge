#pragma once

#include "acceleration.hpp"

namespace adjointforge {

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
    ~ParallelEvaluator();
    ParallelEvaluator(const ParallelEvaluator&) = delete;
    ParallelEvaluator& operator=(const ParallelEvaluator&) = delete;
    ParallelEvaluator(ParallelEvaluator&&) noexcept;
    ParallelEvaluator& operator=(ParallelEvaluator&&) noexcept;

    std::size_t workers() const noexcept;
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

} // namespace adjointforge
