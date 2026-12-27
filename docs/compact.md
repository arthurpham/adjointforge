# Compact value-only replay

A long sequence of steps can require very few values at once. For example,
a daily insurance projection might carry survival, discount factors and
several running totals between steps. A `ValuePlan` assigns each intermediate
a scratch slot and recycles that slot after its final read. Outputs remain
live until the entire row has finished.

Use the header-only C++17 target `AdjointForge::AdjointForge`.

```cpp
#include <adjointforge/compact.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input();
    auto y = x;
    for (int i = 0; i < 1000; ++i) y = -y;
    const af::ValuePlan model(r.finalize(y));
    auto scratch = model.createWorkspace();

    const std::vector<double> inputs{1, 2, 3};
    std::vector<double> results(3);
    model.evaluateBatch(scratch, inputs, 3, results);
    return results == inputs && model.workspaceBytes() == sizeof(double) ? 0 : 1;
}
```

For one row call `model.evaluate(scratch, inputs, outputs)` with vectors
containing exactly one scenario. The batch overload also accepts a
[BatchView](batch.md#caller-owned-arrays). Results follow the recorded
output order, including repeated outputs. Each call checks all inputs and
every forward operation, including both arms of a selection. Preflight
errors leave the caller's buffers unchanged. On a numerical failure,
completed rows remain valid and the failed row and all later outputs
become quiet NaNs.

## Budgeting for a shared plan

All inputs have slots at the beginning of replay. A node may overwrite an
operand after reading it for the last time, including in a fused operation
that uses the same operand more than once. The plan leaves the original
graph unchanged and does not simplify arithmetic. It accepts both optimized
and deserialized functions.

- `workspaceBytes()` counts eight bytes per peak live slot per worker.
  A normal `WorkspaceMode::valuesOnly` workspace stores eight bytes per node.
- `mappingBytes()` reports the shared slot map. Each node uses one byte for
  up to 256 slots, two through 65,536 slots and four beyond that.
- For W callers, compare `mappingBytes() + W * workspaceBytes()` with the
  original W workspaces. Both estimates exclude graph storage, caller
  buffers and allocator overhead. Schedule construction also needs temporary
  arrays proportional to graph size. Prepare once and share plan copies.
  Give each concurrent invocation its own workspace.

## Choosing an execution mode

This plan runs scalar value-only evaluations. The extra slot lookups can
cost time. Graphs with many simultaneous outputs can save little memory.
Measure both footprint and replay cost with the
[long projection benchmark](../benchmarks/compact.md) and your own models.
Use the ordinary function for later reverse sweeps, or the compiled
[accelerator](acceleration.md) for SIMD batches.
