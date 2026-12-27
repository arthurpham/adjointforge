#pragma once

#include <cstddef>

namespace adjointforge {

// Contiguous row-major buffers. Sizes count doubles, never bytes.
// The caller owns the memory until the synchronous evaluation returns.
struct ConstBufferView {
    const double* data = nullptr;
    std::size_t size = 0;
};

struct BufferView {
    double* data = nullptr;
    std::size_t size = 0;
};

struct BatchView {
    std::size_t rows;
    ConstBufferView inputs;
    BufferView values;
};

} // namespace adjointforge
