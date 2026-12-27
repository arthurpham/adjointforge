# Checkpointed reverse mode

Use the header-only C++17 `CheckpointPlan` when you need first derivatives
on a long graph with relatively few values live at any one time. It returns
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
the ordinary batch layout. The gradient destination is required. The selected
output index defaults to zero. Provide one weight per output per row for
`evaluateBatchVjp`. Copies of a plan share an immutable schedule. Create one
workspace per concurrent caller and keep inputs unchanged for the whole call.

Every forward value is checked, even on a branch with zero reverse weight.
Validation errors leave destinations untouched. Numerical failures keep
the completed prefix, fill both destinations with quiet NaNs from the
failed row onward and leave the workspace reusable.

## Memory and time

The [slot map](compact.md) records where each live value resides. A checkpoint
saves those slots at each block boundary. The last block stays in memory and
each earlier block runs a second time before its reverse pass. The original
order of operations and reverse accumulation are preserved. Reverse replay
reuses forward slots for adjoints in the opposite lifetime order.

For S live slots, K blocks and at most B computed nodes in a block,
`workspaceBytes()` counts `8 × (K × S + B)` bytes per caller. This covers
K−1 checkpoints, the working slots and one local block. `mappingBytes()`
reports the additional shared map. Neither count includes the common graph,
caller buffers, allocator overhead or temporary schedule construction.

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
