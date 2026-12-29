#pragma once

#include "acceleration.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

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

// Describe statistics of graph outputs without recording the statistics
// themselves. Each method returns the first new index in the sums buffer.
class Aggregation {
    friend struct detail::ReductionModel;
    enum class Kind { sum, positivePart, square, product, squaredProduct, cumulative };
    struct Entry {
        Kind kind;
        std::size_t first, second, offset;
        std::vector<double> levels;
        double inverseStep;
    };
    std::vector<Entry> entries_;
    std::size_t append(Kind kind, std::size_t first, std::size_t second,
                       std::vector<double> levels = {});
public:
    std::size_t size() const noexcept;
    std::size_t addSum(std::size_t output);
    std::size_t addPositivePart(std::size_t output);
    std::size_t addSquare(std::size_t output);
    std::size_t addProduct(std::size_t first, std::size_t second);
    std::size_t addSquaredProduct(std::size_t first, std::size_t second);
    // One inclusive count per finite, nondecreasing threshold. Ties count.
    std::size_t addCumulativeCounts(std::size_t output, std::vector<double> thresholds);
};

// Replays a single recorded row with a shared input prefix. Owns the worker
// pool and all numeric scratch. Calls on the same reducer are serialized.
class LoopReducer {
    std::unique_ptr<detail::ReductionState> state_;
    void generate(std::size_t rows, ConstBufferView shared, void* context,
                  detail::FillRows fill, ReductionResult result);
public:
    LoopReducer(const Accelerator& plan, std::size_t sharedInputs, ReductionOptions options = {});
    // The reducer keeps its own copy of the aggregation. gradientOutput
    // continues to index the original graph even when its sum is omitted.
    LoopReducer(const Accelerator& plan, std::size_t sharedInputs, ReductionOptions options,
                const Aggregation& aggregation);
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
