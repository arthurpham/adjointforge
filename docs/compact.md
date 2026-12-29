# Compact values and directional derivatives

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

## Jacobian-vector products

A second workspace type evaluates all values and their directional derivatives
in one call. The same plan and slot map serve both types of workspace.

```cpp
// With model, inputs and results from the example above
auto dual = model.createJvpWorkspace();
const std::vector<double> directions{0.25, 0.5, 1};
std::vector<double> changes(3);
model.evaluateBatchJvp(dual, inputs, directions, 3, results, changes);
```

For one row use `evaluateJvp(dual, inputs, directions, results, changes)`.
For raw arrays use `evaluateBatchJvp(dual, batch, directions, changes)` with a
`BatchView`, a `ConstBufferView` and a `BufferView`. In either API the
directions have the input shape and changes have the output shape. Read-only
buffers can overlap. Both destinations must be disjoint from all other
buffers. A failed row and every subsequent row receive NaNs in both arrays.

Straight-line graphs compute a value and its tangent together before recycling
any operands. For a graph with a choice, comparison, min/max or a cancelling
operation such as `x - x`, an initial value sweep records branch decisions.
A backward pass through these decisions marks the [active derivative paths](jvp.md).
This keeps a singular derivative in an unused arm from failing an otherwise
valid evaluation. Both arms still need well-defined values.

## Budgeting for a shared plan

All inputs have slots at the beginning of replay. A node may overwrite an
operand after reading it for the last time, including in a fused operation
that uses the same operand more than once. The plan leaves the original
graph unchanged and does not simplify arithmetic. It accepts both optimized
and deserialized functions.

- `workspaceBytes()` counts eight bytes per peak live slot per worker.
  A normal `WorkspaceMode::valuesOnly` workspace stores eight bytes per node.
- `jvpWorkspaceBytes()` counts two doubles per live slot and, when needed,
  one path bit per node plus one decision bit per selection, minimum and
  maximum. Round the two bit arrays separately to whole bytes. Ordinary
  JVP replay uses two doubles per node.
- `mappingBytes()` reports the shared slot map. Each node uses one byte for
  up to 256 slots, two through 65,536 slots and four beyond that.
- For W callers, compare `mappingBytes() + W * workspaceBytes()` with the
  original W workspaces. Both estimates exclude graph storage, caller
  buffers and allocator overhead. Prepare once and share plan copies.
  Give each concurrent invocation its own workspace.

The planner walks the graph backwards to count live values and mark the
last read of each operand. During the forward walk it replaces each mask
with a slot index. For up to 256 slots these masks use the final map's
own storage. Wider layouts use a temporary byte per node in addition to
the final map. All layouts keep a temporary list of free slots that can
grow with the number of simultaneous values. The [preparation benchmark](../benchmarks/preparation.md)
measures peak storage during planning.

## Choosing an execution mode

This plan runs scalar value and JVP evaluations. The extra slot lookups can
cost time. Graphs with many simultaneous outputs can save little memory.
Measure both footprint and replay cost with the
[long projection benchmark](../benchmarks/compact.md) and your own models.
Use [checkpointing](checkpoint.md) for gradients and Hessian-vector
products, the ordinary function for repeated reverse sweeps, or the compiled
[accelerator](acceleration.md) for SIMD batches.
