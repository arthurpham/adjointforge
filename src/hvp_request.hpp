#pragma once

#include <adjointforge/hvp.hpp>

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

} // namespace adjointforge::detail
