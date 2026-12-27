#pragma once

#include "dispatch.hpp"

namespace adjointforge::detail {

// Move a square of row-major data into registers. All row lengths and
// starting offsets are allowed, including unaligned caller buffers.
template<class Ops, class Consume>
inline void readRows(const double* rows, Index columns, Consume consume) {
    using Vec = typename Ops::Vec;
    constexpr Index width = Ops::width;
    Index i = 0;
    for (; columns - i >= width; i += width) {
        Vec tile[width];
        for (Index j = 0; j < width; ++j) {
            tile[j] = Ops::load(rows + j * columns + i);
            if (!Ops::finite(tile[j])) throw std::domain_error("Expected a finite number");
        }
        Ops::transpose(tile);
        for (Index j = 0; j < width; ++j) consume(i + j, tile[j]);
    }
    // Finish partial columns without reading past a caller's row. Keep
    // finite checks inside this instruction-set-specific translation unit.
    for (; i < columns; ++i) {
        double tail[width];
        for (Index j = 0; j < width; ++j) tail[j] = rows[j * columns + i];
        const Vec x = Ops::load(tail);
        if (!Ops::finite(x)) throw std::domain_error("Expected a finite number");
        consume(i, x);
    }
}

// Output slots can be repeated or out of order. Input gradients always
// occupy the first slots in declaration order.
template<class Ops, class SlotAt>
inline void unpackRows(const double* packed, Index columns, double* rows, SlotAt slot) {
    constexpr Index width = Ops::width;
    Index i = 0;
    for (; columns - i >= width; i += width) {
        typename Ops::Vec tile[width];
        for (Index j = 0; j < width; ++j)
            tile[j] = Ops::load(packed + slot(i + j) * width);
        Ops::transpose(tile);
        for (Index j = 0; j < width; ++j)
            Ops::store(rows + j * columns + i, tile[j]);
    }
    for (; i < columns; ++i)
        for (Index j = 0; j < width; ++j)
            rows[j * columns + i] = packed[slot(i) * width + j];
}

} // namespace adjointforge::detail
