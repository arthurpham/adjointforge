# Checkpointed gradients and Hessian-vector products

Use the header-only C++17 `CheckpointPlan` for a long graph with relatively
few values live at any one time. First-order evaluation returns
every output and either one selected gradient or one weighted combination of
output gradients per row. It recomputes intermediate values to save memory.

```cpp
#include <adjointforge/checkpoint.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input();
    auto y = x;
    for (int i = 0; i < 10000; ++i) y = y + x;
    const af::CheckpointPlan plan(r.finalize({y, y*x}));
    auto w = plan.createWorkspace();
    std::vector<double> xrows{2, 3}, prices(4), gradient(2);
    plan.evaluateBatch(w, xrows, 2, prices, gradient, 1);
    if (gradient[0] != 40004 || gradient[1] != 60006) return 1;
    const std::vector<double> weights{1, 0, 0, -1};
    plan.evaluateBatchVjp(w, xrows, 2, prices, weights, gradient);
    return gradient[0] == 10001 && gradient[1] == -60006 ? 0 : 1;
}
```

The vector and [raw buffer overloads](batch.md#caller-owned-arrays) follow
the ordinary batch layout. Call `plan.evaluateBatch(w, xrows, 2, prices)`
to reuse the workspace for values alone and skip checkpoint storage and
the reverse pass. When requesting a gradient, the selected output index
defaults to zero. Provide one weight per output per row for
`evaluateBatchVjp`. Copies of a plan share an immutable schedule. Create one
workspace per concurrent caller and keep inputs unchanged for the whole call.
For many independent rows, [worker pools](parallel.md#large-graphs) can
share the plan and prepare the workspaces for you.

Every forward value is checked, even on a branch with zero reverse weight.
Validation errors leave destinations untouched. Numerical failures keep
the completed prefix, fill both destinations with quiet NaNs from the
failed row onward and leave the workspace reusable.

## Hessian-vector products

For one selected output, `evaluateHvp` returns its value and writes the
gradient and the product of its Hessian with an input direction. For example,
use the same plan as above and evaluate the second output at `x = 2`.

```cpp
auto h = plan.createHvpWorkspace();
std::vector<double> g(1), product(1);
double value = plan.evaluateHvp(h, {2}, {3}, g, product, 1);
// value == 40004, g[0] == 40004, product[0] == 60006
```

The single-point call follows [SecondOrder](second_order.md). Invalid inputs,
nonfinite directions and buffer errors leave both destinations unchanged.
If differentiation fails, both receive quiet NaNs.

Use `evaluateBatchHvp(h, inputs, directions, rows, values, gradients, products, output)`
for multiple points. The raw overload takes `h, batch, directions, gradients,
products, output`. Both use the [packed HVP layout](hvp.md). The values array
has **one scalar per row**. The other arrays have one entry per input per row.
Read-only arrays may overlap. All destinations must be disjoint. A numerical
error invalidates the failing row and all subsequent rows in all three
destinations. An unselected output must have a valid primal, but its
derivatives can be singular.

The HVP workspace checkpoints both values and directional derivatives.
Each reverse block reconstructs the local data, then propagates both
adjoints and their directional derivatives. `hvpWorkspaceBytes()` counts
twice the first-order scratch plus any derivative path bits. Selecting one
of several outputs uses one bit per node. A single-output straight-line
graph without comparisons or cancellations needs no path bits. Each
selection, minimum or maximum adds one branch bit. Round each bit array
up to a whole byte.

## Dense matrices

Use the same workspaces for a full Jacobian or a selected output's Hessian
at one point. With M outputs and N inputs, supply M values and M × N
Jacobian entries, or N × N Hessian entries. Matrices use row-major order.

```cpp
#include <adjointforge/checkpoint.hpp>
#include <vector>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const af::CheckpointPlan plan(r.finalize({x*y, x*x + y}));
    auto w = plan.createWorkspace();
    auto second = plan.createHvpWorkspace();
    std::vector<double> values(2), j(4), h(4);
    plan.jacobian(w, {2,5}, values, j);
    plan.hessian(second, {2,5}, h, 1);
    return values == std::vector<double>{10,9} &&
           j == std::vector<double>{5,2,4,1} &&
           h == std::vector<double>{2,0,0,0} ? 0 : 1;
}
```

`jacobian` records the forward checkpoints once and reuses them for
each output row. `hessian` defaults to output zero and uses one
Hessian-vector product per input. The columns share the derivative path
for this point. Each unit direction temporarily occupies a row of the
destination. The final transpose preserves computed column order even
when mixed partials differ slightly through rounding.

Use distinct input and destination vectors. Wrong dimensions, aliases,
incompatible workspaces, output index errors and nonfinite inputs leave
destinations untouched. Evaluation failures set **all** entries in the
destinations to quiet NaNs and rethrow. An input-free model still
evaluates its outputs and requires an empty matrix.

Successful calls use the existing workspace without further library heap
allocation. Include the caller's matrix in the memory budget. Check size
products before allocating, especially on Win32. For wider models,
use the same workspace for [sparse Jacobians](sparse.md#long-graphs)
or evaluate one direction at a time.

## Memory and time

The [slot map](compact.md) records where each live value resides. A checkpoint
saves those slots at each block boundary. The first reverse sweep starts
with the last block still in memory. For one output the reverse sweep
starts at that output. For weighted gradients it starts at the last
recorded result with a nonzero weight. Later operations cannot feed an
earlier output. Sparse sweeps can also skip inactive blocks between
outputs. The original forward evaluation still checks every operation. Reverse replay preserves accumulation order and
reuses forward slots for adjoints in the opposite lifetime order.

For S live slots, K blocks and at most B computed nodes in a block,
`workspaceBytes()` counts `8 × (K × S + B)` bytes per caller. This covers
K−1 checkpoints, the working slots and one local block. `mappingBytes()`
reports the additional shared map. Call `plan.valuePlan()` to share that
same map with [compact value and JVP replay](compact.md). The returned plan
remains usable after the original plan goes out of scope.
The byte counts exclude the common graph, caller buffers, allocator overhead
and temporary schedule construction.

The optional second constructor argument limits computed nodes per block.
Zero selects an automatic size near the square root of the product of live
slots and computed nodes. The plan can select a single block to avoid costly
snapshots. Inspect `blockSize()` and `blockCount()` to see the actual layout.
For input-only graphs the single block has size zero.

Compare total storage and timing with ordinary reverse mode before choosing.
A very small block limit or a wide graph can increase memory use. The
[insurance benchmark](../benchmarks/compact.md) measures both paths.
Use ordinary replay when retaining all values for repeated reverse sweeps,
or the [compiled extension](acceleration.md) for SIMD batches.
