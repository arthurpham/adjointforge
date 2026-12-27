#pragma once

#include "native.hpp"

namespace adjointforge::detail {

// Inputs and outputs are transposed only at block boundaries. Every node
// occupies one complete vector. A null adjoint buffer requests prices only.
struct HvpRows {
    const double* directions;
    double* products;
    bool dense = false; // Lanes represent basis columns at a single point.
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
    const HvpRows* hvp = nullptr;
};

void laneTangent(const Block&, Index i, Index width, double* tangent);
void laneCurvature(const Block&, Index i, Index width, const double* tangent, double* curvature);
void laneForward(const Block&, Index i, Index width);
void laneReverse(const Block&, Index i, Index width);

using Kernel = void (*)(const Block&);
void runSse2(const Block&);
void runAvx2(const Block&);
void runAvx512(const Block&);

} // namespace adjointforge::detail
