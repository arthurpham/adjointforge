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
    return {directionalBatch(inputs, directions, rows, values, tangents),
            {directions.data(), directions.size()}, {tangents.data(), tangents.size()}};
}

} // namespace adjointforge::detail
