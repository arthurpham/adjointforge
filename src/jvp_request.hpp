#pragma once

#include <adjointforge/jvp.hpp>

namespace adjointforge::detail {

struct JvpRequest {
    BatchView batch;
    ConstBufferView directions;
    BufferView tangents;
};

inline JvpRequest vectorJvp(const std::vector<double>& inputs,
                            const std::vector<double>& directions, Index rows,
                            std::vector<double>& values, std::vector<double>& tangents) {
    if (&values == &tangents || &values == &inputs || &values == &directions ||
        &tangents == &inputs || &tangents == &directions)
        throw std::invalid_argument("JVP destinations must be distinct");
    return {{rows, {inputs.data(), inputs.size()}, {values.data(), values.size()}},
            {directions.data(), directions.size()}, {tangents.data(), tangents.size()}};
}

} // namespace adjointforge::detail
