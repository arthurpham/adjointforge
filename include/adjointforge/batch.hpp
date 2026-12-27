#pragma once

#include "adjointforge.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace adjointforge {
namespace detail {

// References are valid for one synchronous call, including all worker ranges.
// A null seed buffer selects the ordinary single-output reverse sweep.
struct BatchRequest {
    const std::vector<double>& inputs;
    std::vector<double>& values;
    std::vector<double>* gradients;
    Index output;
    const std::vector<double>* seeds = nullptr;
};

inline void validateBatch(const Function& f, const Workspace& w, const BatchRequest& job,
                          Index rows) {
    if (!f.accepts(w)) throw std::invalid_argument("Incompatible batch workspace");
    if (job.gradients && !w.supportsDerivatives())
        throw std::invalid_argument("Value-only workspace");
    if (&job.inputs == &job.values || job.gradients == &job.inputs || job.gradients == &job.values ||
        (job.seeds && (job.seeds == &job.values || job.seeds == job.gradients)))
        throw std::invalid_argument("Batch destinations must be distinct from all other buffers");
    if (job.output >= f.outputCount())
        throw std::out_of_range("Batch output index");

    const auto n = f.inputCount(), m = f.outputCount();
    // max_size also accounts for the byte and pointer limits on 32-bit hosts.
    if (rows > job.values.max_size() / m || (n && rows > job.inputs.max_size() / n))
        throw std::length_error("Batch dimensions exceed vector capacity");
    if (job.inputs.size() != rows * n || job.values.size() != rows * m ||
        (job.gradients && job.gradients->size() != rows * n) ||
        (job.seeds && job.seeds->size() != rows * m))
        throw std::invalid_argument("Incorrect batch buffer size");
}

inline void invalidateRows(const Function& f, Index row, Index end, const BatchRequest& job) {
    const auto missing = std::numeric_limits<double>::quiet_NaN();
    const auto m = f.outputCount(), n = f.inputCount();
    std::fill_n(job.values.data() + row * m, (end - row) * m, missing);
    if (job.gradients && n)
        std::fill_n(job.gradients->data() + row * n, (end - row) * n, missing);
}

inline void scalarRows(const Function& f, Workspace& w, const BatchRequest& job,
                       Index row, Index end) {
    const auto n = f.inputCount(), m = f.outputCount();
    try {
        for (; row < end; ++row) {
            w.setInputs(n ? job.inputs.data() + row * n : nullptr, n);
            f.forward(w);
            if (job.seeds) f.reverse(w, job.seeds->data() + row * m, m);
            else if (job.gradients) f.reverse(w, job.output);
            for (Index k = 0; k < m; ++k)
                job.values[row * m + k] = w.value(k);
            if (job.gradients) {
                for (Index j = 0; j < n; ++j)
                    (*job.gradients)[row * n + j] = w.gradient(j);
            }
        }
    } catch (...) {
        invalidateRows(f, row, end, job);
        throw;
    }
}

} // namespace detail

// Evaluate every output and optionally differentiate one output per row.
// All matrices are row-major. The caller owns and sizes each buffer.
inline void evaluateBatch(const Function& f, Workspace& w,
                          const std::vector<double>& inputs, std::size_t rows,
                          std::vector<double>& values,
                          std::vector<double>* gradients = nullptr,
                          std::size_t output = 0) {
    const detail::BatchRequest job{inputs, values, gradients, output};
    detail::validateBatch(f, w, job, rows);
    detail::scalarRows(f, w, job, 0, rows);
}

// One vector-Jacobian product per row. Weights have the same shape as
// values. Each gradient row is the weighted sum of that row's output gradients.
inline void evaluateBatchVjp(const Function& f, Workspace& w,
                             const std::vector<double>& inputs, std::size_t rows,
                             std::vector<double>& values, const std::vector<double>& seeds,
                             std::vector<double>& gradients) {
    const detail::BatchRequest job{inputs, values, &gradients, 0, &seeds};
    detail::validateBatch(f, w, job, rows);
    detail::scalarRows(f, w, job, 0, rows);
}

} // namespace adjointforge
