#pragma once

#include "../batch.hpp"

namespace adjointforge::detail {

struct HvpRequest {
    BatchView batch;
    ConstBufferView directions;
    BufferView gradients, products;
    Index output;
};

inline HvpRequest vectorHvp(const std::vector<double>& inputs,
                            const std::vector<double>& directions, Index rows,
                            std::vector<double>& values, std::vector<double>& gradients,
                            std::vector<double>& products, Index output) {
    for (auto dest : {&values, &gradients, &products})
        if (dest == &inputs || dest == &directions)
            throw std::invalid_argument("HVP destination aliases an input");
    if (&values == &gradients || &values == &products || &gradients == &products)
        throw std::invalid_argument("HVP destinations must be distinct");
    return {{rows, {inputs.data(), inputs.size()}, {values.data(), values.size()}},
            {directions.data(), directions.size()}, {gradients.data(), gradients.size()},
            {products.data(), products.size()}, output};
}

inline void validateHvp(const Function& f, BatchView batch, ConstBufferView directions,
                        BufferView gradients, BufferView products, Index output) {
    if (output >= f.outputCount()) throw std::out_of_range("HVP output index");
    const auto n = f.inputCount();
    constexpr auto capacity = static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)()) /
                              sizeof(double);
    if (batch.rows > capacity || (n && batch.rows > capacity / n))
        throw std::length_error("HVP dimensions exceed addressable storage");
    const auto size = batch.rows * n;
    if (batch.values.size != batch.rows || batch.inputs.size != size ||
        directions.size != size || gradients.size != size || products.size != size)
        throw std::invalid_argument("Wrong HVP buffer size");
    const auto x = bufferRange(batch.inputs.data, size), d = bufferRange(directions.data, size);
    const auto y = bufferRange(batch.values.data, batch.rows);
    const auto g = bufferRange(gradients.data, size), h = bufferRange(products.data, size);
    if (y.overlaps(x) || g.overlaps(x) || h.overlaps(x) ||
        y.overlaps(d) || g.overlaps(d) || h.overlaps(d) ||
        y.overlaps(g) || y.overlaps(h) || g.overlaps(h))
        throw std::invalid_argument("Overlapping HVP destinations");
}

inline void invalidateHvp(Index n, const HvpRequest& job, Index row, Index end) {
    const auto missing = std::numeric_limits<double>::quiet_NaN();
    std::fill_n(job.batch.values.data + row, end - row, missing);
    if (n) {
        std::fill_n(job.gradients.data + row * n, (end - row) * n, missing);
        std::fill_n(job.products.data + row * n, (end - row) * n, missing);
    }
}

} // namespace adjointforge::detail
