#pragma once

#include "adjointforge.hpp"
#include "buffer.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace adjointforge {
namespace detail {

// Descriptors are copied by value. Optional buffers distinguish a zero-size
// derivative request (a constant model) from a price-only evaluation.
struct BatchRequest {
    BatchView batch;
    std::optional<BufferView> gradients;
    Index output;
    std::optional<ConstBufferView> seeds = std::nullopt;
};

inline BatchRequest vectorBatch(const std::vector<double>& inputs, Index rows,
                                std::vector<double>& values, std::vector<double>* gradients,
                                Index output, const std::vector<double>* seeds = nullptr) {
    // Preserve object identity checks even for empty vectors.
    if (&inputs == &values || gradients == &inputs || gradients == &values ||
        (seeds && (seeds == &values || seeds == gradients)))
        throw std::invalid_argument("Batch destinations must be distinct from all other buffers");
    const BatchView view{rows, {inputs.data(), inputs.size()}, {values.data(), values.size()}};
    BatchRequest job{view, std::nullopt, output};
    if (gradients) job.gradients = BufferView{gradients->data(), gradients->size()};
    if (seeds) job.seeds = ConstBufferView{seeds->data(), seeds->size()};
    return job;
}

// Compare integer address intervals so unrelated allocations never require
// pointer subtraction. Only the caller can guarantee actual storage lifetime.
struct BufferRange {
    std::uintptr_t begin = 0, end = 0;
    bool overlaps(BufferRange other) const noexcept {
        return begin < other.end && other.begin < end;
    }
};

inline BufferRange bufferRange(const double* data, Index size) {
    if (!size) return {};
    const auto first = reinterpret_cast<std::uintptr_t>(data);
#if defined(_MSC_VER) && defined(_M_IX86) && !defined(__clang__)
    // 32-bit MSVC can place genuine double arrays on a 4-byte aligned
    // stack despite alignof(double) being 8. SIMD transposes use unaligned
    // loads and stores for caller-owned buffers.
    constexpr auto alignment = alignof(std::uint32_t);
#else
    constexpr auto alignment = alignof(double);
#endif
    if (!data || first % alignment)
        throw std::invalid_argument("Invalid double buffer address");
    if (size > ((std::numeric_limits<std::uintptr_t>::max)() - first) / sizeof(double))
        throw std::length_error("Batch buffer address range exceeds capacity");
    return {first, first + size * sizeof(double)};
}

inline void validateBuffers(const Function& f, const BatchRequest& job) {
    if (job.output >= f.outputCount()) throw std::out_of_range("Batch output index");

    const auto n = f.inputCount(), m = f.outputCount();
    const auto& b = job.batch;
    constexpr auto capacity = static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)()) /
                              sizeof(double);
    if (b.rows > capacity / m || (n && b.rows > capacity / n))
        throw std::length_error("Batch dimensions exceed addressable storage");
    if (b.inputs.size != b.rows * n || b.values.size != b.rows * m ||
        (job.gradients && job.gradients->size != b.rows * n) ||
        (job.seeds && job.seeds->size != b.rows * m))
        throw std::invalid_argument("Incorrect batch buffer size");

    const auto x = bufferRange(b.inputs.data, b.inputs.size);
    const auto y = bufferRange(b.values.data, b.values.size);
    const auto g = job.gradients ? bufferRange(job.gradients->data, job.gradients->size) : BufferRange{};
    const auto s = job.seeds ? bufferRange(job.seeds->data, job.seeds->size) : BufferRange{};
    if (y.overlaps(x) || g.overlaps(x) || g.overlaps(y) || y.overlaps(s) || g.overlaps(s))
        throw std::invalid_argument("Batch buffers overlap a destination");
}

struct JvpRequest {
    BatchView batch;
    ConstBufferView directions;
    BufferView tangents;
};

inline BatchView directionalBatch(const std::vector<double>& inputs,
                                  const std::vector<double>& directions, Index rows,
                                  std::vector<double>& values, std::vector<double>& tangents) {
    if (&values == &tangents || &values == &inputs || &values == &directions ||
        &tangents == &inputs || &tangents == &directions)
        throw std::invalid_argument("JVP destinations must be distinct");
    return {rows, {inputs.data(), inputs.size()}, {values.data(), values.size()}};
}

inline void validateDirectional(const Function& f, BatchView batch,
                                ConstBufferView directions, BufferView tangents) {
    validateBuffers(f, {batch, std::nullopt, 0});
    if (directions.size != batch.inputs.size || tangents.size != batch.values.size)
        throw std::invalid_argument("Wrong JVP buffer size");
    const auto x = bufferRange(batch.inputs.data, batch.inputs.size);
    const auto y = bufferRange(batch.values.data, batch.values.size);
    const auto d = bufferRange(directions.data, directions.size);
    const auto t = bufferRange(tangents.data, tangents.size);
    if (d.overlaps(y) || t.overlaps(x) || t.overlaps(y) || t.overlaps(d))
        throw std::invalid_argument("Overlapping JVP destinations");
}

inline void validateBatch(const Function& f, const Workspace& w, const BatchRequest& job) {
    if (!f.accepts(w)) throw std::invalid_argument("Incompatible batch workspace");
    if (job.gradients && !w.supportsDerivatives())
        throw std::invalid_argument("Value-only workspace");
    validateBuffers(f, job);
}

inline void invalidateRows(const Function& f, Index row, Index end, const BatchRequest& job) {
    const auto missing = std::numeric_limits<double>::quiet_NaN();
    const auto m = f.outputCount(), n = f.inputCount();
    std::fill_n(job.batch.values.data + row * m, (end - row) * m, missing);
    if (job.gradients && n)
        std::fill_n(job.gradients->data + row * n, (end - row) * n, missing);
}

template<class Evaluate>
inline void scalarRows(const Function& f, const BatchRequest& job, Index row, Index end,
                       Evaluate evaluate) {
    const auto n = f.inputCount(), m = f.outputCount();
    try {
        for (; row < end; ++row) {
            const auto& w = evaluate(n ? job.batch.inputs.data + row * n : nullptr,
                                     job.seeds ? job.seeds->data + row * m : nullptr);
            for (Index k = 0; k < m; ++k)
                job.batch.values.data[row * m + k] = w.value(k);
            if (job.gradients) {
                for (Index j = 0; j < n; ++j)
                    job.gradients->data[row * n + j] = w.gradient(j);
            }
        }
    } catch (...) {
        invalidateRows(f, row, end, job);
        throw;
    }
}

inline void scalarBatch(const Function& f, Workspace& w, const BatchRequest& job) {
    validateBatch(f, w, job);
    scalarRows(f, job, 0, job.batch.rows, [&](const double* x, const double* seeds) -> const Workspace& {
        w.setInputs(x, f.inputCount());
        f.forward(w);
        if (seeds) f.reverse(w, seeds, f.outputCount());
        else if (job.gradients) f.reverse(w, job.output);
        return w;
    });
}
} // namespace detail

// Evaluate every output and optionally differentiate one output per row.
// All matrices are row-major. The caller owns and sizes each buffer.
inline void evaluateBatch(const Function& f, Workspace& w,
                          const std::vector<double>& inputs, std::size_t rows,
                          std::vector<double>& values,
                          std::vector<double>* gradients = nullptr,
                          std::size_t output = 0) {
    detail::scalarBatch(f, w, detail::vectorBatch(inputs, rows, values, gradients, output));
}

inline void evaluateBatch(const Function& f, Workspace& w, BatchView batch) {
    detail::scalarBatch(f, w, {batch, std::nullopt, 0});
}

inline void evaluateBatch(const Function& f, Workspace& w, BatchView batch,
                          BufferView gradients, std::size_t output = 0) {
    detail::scalarBatch(f, w, {batch, gradients, output});
}

// One vector-Jacobian product per row. Weights have the same shape as
// values. Each gradient row is the weighted sum of that row's output gradients.
inline void evaluateBatchVjp(const Function& f, Workspace& w,
                             const std::vector<double>& inputs, std::size_t rows,
                             std::vector<double>& values, const std::vector<double>& seeds,
                             std::vector<double>& gradients) {
    detail::scalarBatch(f, w, detail::vectorBatch(inputs, rows, values, &gradients, 0, &seeds));
}

inline void evaluateBatchVjp(const Function& f, Workspace& w, BatchView batch,
                             ConstBufferView seeds, BufferView gradients) {
    detail::scalarBatch(f, w, {batch, gradients, 0, seeds});
}

} // namespace adjointforge
