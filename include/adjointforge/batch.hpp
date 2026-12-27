#pragma once

#include "adjointforge.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace adjointforge {

namespace detail {
inline void validateBatch(const Function& f, const Workspace& w,
                          const std::vector<double>& inputs, std::size_t rows,
                          const std::vector<double>& values,
                          const std::vector<double>* gradients, std::size_t output) {
    if (!f.accepts(w)) throw std::invalid_argument("Incompatible batch workspace");
    if (gradients && !w.supportsDerivatives())
        throw std::invalid_argument("Value-only workspace");
    if (&inputs == &values || gradients == &inputs || gradients == &values)
        throw std::invalid_argument("Batch buffers must be distinct");
    if (output >= f.outputCount())
        throw std::out_of_range("Batch output index");

    const auto n = f.inputCount();
    const auto m = f.outputCount();
    // max_size also accounts for the byte and pointer limits on 32-bit hosts.
    if (rows > values.max_size() / m || (n && rows > inputs.max_size() / n))
        throw std::length_error("Batch dimensions exceed vector capacity");
    if (inputs.size() != rows * n || values.size() != rows * m ||
        (gradients && gradients->size() != rows * n))
        throw std::invalid_argument("Incorrect batch buffer size");
}

inline void invalidateRows(const Function& f, std::size_t row, std::size_t end,
                           std::vector<double>& values, std::vector<double>* gradients) {
    const auto missing = std::numeric_limits<double>::quiet_NaN();
    const auto m = f.outputCount(), n = f.inputCount();
    std::fill_n(values.data() + row * m, (end - row) * m, missing);
    if (gradients && n)
        std::fill_n(gradients->data() + row * n, (end - row) * n, missing);
}

inline void scalarRows(const Function& f, Workspace& w,
                       const std::vector<double>& inputs, std::size_t rows,
                       std::vector<double>& values, std::vector<double>* gradients,
                       std::size_t output, std::size_t row) {
    const auto n = f.inputCount();
    const auto m = f.outputCount();
    try {
        for (; row < rows; ++row) {
            w.setInputs(n ? inputs.data() + row * n : nullptr, n);
            f.forward(w);
            if (gradients) f.reverse(w, output);
            for (std::size_t k = 0; k < m; ++k)
                values[row * m + k] = w.value(k);
            if (gradients) {
                for (std::size_t j = 0; j < n; ++j)
                    (*gradients)[row * n + j] = w.gradient(j);
            }
        }
    } catch (...) {
        // Keep completed rows and invalidate the entire uncomputed suffix.
        invalidateRows(f, row, rows, values, gradients);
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
    detail::validateBatch(f, w, inputs, rows, values, gradients, output);
    detail::scalarRows(f, w, inputs, rows, values, gradients, output, 0);
}

} // namespace adjointforge
