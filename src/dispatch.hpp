#pragma once

#include "native.hpp"

namespace adjointforge::detail {

// Inputs and outputs are transposed only at block boundaries. Every node
// occupies one complete vector. A null adjoint buffer requests prices only.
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
};

void laneForward(const Block&, Index i, Index width);
void laneReverse(const Block&, Index i, Index width);

using Kernel = void (*)(const Block&);
void runSse2(const Block&);
void runAvx2(const Block&);
void runAvx512(const Block&);

} // namespace adjointforge::detail
