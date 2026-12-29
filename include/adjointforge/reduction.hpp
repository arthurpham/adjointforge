#pragma once

#include "acceleration.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace adjointforge {

struct ReductionOptions {
    std::size_t groups = 1;
    std::size_t workers = 1; // includes the caller, at most groups
    // Sum the gradient of this graph output with respect to the shared inputs.
    // Leaving it empty prepares a values-only evaluation.
    std::optional<std::size_t> gradientOutput = std::nullopt;
};

struct ReductionResult {
    BufferView sums;
    BufferView gradients{};
    // Optional group-major copies of the partial sums before the final fold.
    BufferView groupSums{};
    BufferView groupGradients{};
};

namespace detail {
struct ReductionState;
using FillRows = void (*)(void*, std::size_t, std::size_t, BufferView);
}

// Replays a single recorded row with a shared input prefix. Owns the worker
// pool and all numeric scratch. Calls on the same reducer are serialized.
class LoopReducer {
    std::unique_ptr<detail::ReductionState> state_;
    void generate(std::size_t rows, ConstBufferView shared, void* context,
                  detail::FillRows fill, ReductionResult result);
public:
    LoopReducer(const Accelerator& plan, std::size_t sharedInputs, ReductionOptions options = {});
    ~LoopReducer();
    LoopReducer(const LoopReducer&) = delete;
    LoopReducer& operator=(const LoopReducer&) = delete;
    LoopReducer(LoopReducer&&) noexcept;
    LoopReducer& operator=(LoopReducer&&) noexcept;

    std::size_t groups() const noexcept;
    std::size_t workers() const noexcept;
    std::size_t firstRow(std::size_t rows, std::size_t group) const;
    std::size_t sumCount() const noexcept;
    std::size_t gradientCount() const noexcept;
    std::uint64_t workspaceBytes() const noexcept;

    // Varying inputs contain only the remaining columns, in row-major order.
    void reduce(std::size_t rows, ConstBufferView shared, ConstBufferView varying,
                ReductionResult result);

    // Synchronously fill a temporary row-major tile of varying inputs.
    // Multi-worker runs can call fill concurrently with disjoint row ranges.
    template<class Fill>
    void reduceGenerated(std::size_t rows, ConstBufferView shared, Fill&& fill,
                         ReductionResult result) {
        if constexpr (std::is_pointer_v<std::remove_reference_t<Fill>>) {
            if (!fill) throw std::invalid_argument("Null row generator");
        }
        auto call = [&](std::size_t first, std::size_t count, BufferView tile) {
            fill(first, count, tile);
        };
        generate(rows, shared, &call,
                 [](void* context, std::size_t first, std::size_t count, BufferView tile) {
                     (*static_cast<decltype(call)*>(context))(first, count, tile);
                 }, result);
    }
};

} // namespace adjointforge
