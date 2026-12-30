#pragma once

#include "native.hpp"
#include <adjointforge/acceleration.hpp>

namespace adjointforge::detail {

// Inputs and outputs are transposed only at block boundaries. Every node
// occupies one complete vector. A null adjoint buffer requests prices only.
enum class DirectionMode { hvp, dense, jvp };
struct DirectionalRows {
    const double* directions;
    double* products;
    DirectionMode mode = DirectionMode::hvp;
};

struct PackedReduction {
    Index shared;
    double* sums; // null when a custom aggregation reads the packed values
    double* gradients;
};

struct Block {
    const Program& program;
    double* values;
    double* adjoints;
    Index output;
    const NativePlan* native;
    const double* rowInputs;
    double* rowOutputs;
    double* rowGradients;
    const double* seeds; // optional row-major output weights for this block
    const DirectionalRows* directional = nullptr;
    MathMode math = MathMode::standard;
    const PackedReduction* reduction = nullptr;
    const ReverseSlots* reverse = nullptr;

    Index primal(Index i) const noexcept {
        return reverse ? reverse->primal(i) : i;
    }
};

void laneTangent(const Block&, Index i, Index width, double* tangent);
void laneCurvature(const Block&, Index i, Index width, const double* tangent, double* curvature);
void laneForward(const Block&, Index i, Index width);
void laneReverse(const Block&, double* adjoints, Index i, Index width);

using Kernel = void (*)(const Block&);
void runSse2(const Block&);
void runAvx2(const Block&);
void runAvx512(const Block&);

} // namespace adjointforge::detail
