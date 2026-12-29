# Sparse Jacobians

Use `SparseJacobian` when each output depends on a small subset of the
inputs. The header-only C++17 plan prepares a fixed compressed sparse row
(CSR) pattern and groups independent output rows for reverse evaluation.
The pattern is valid across changes in inputs and branch decisions.

```cpp
#include <adjointforge/sparse.hpp>
#include <vector>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input(), y = r.input(), z = r.input();
    const auto f = r.finalize({x*y, z*z, x+z, 4.0});
    const af::SparseJacobian plan(f);
    auto w = plan.createWorkspace();
    std::vector<double> values(f.outputCount()), entries(plan.nonzeros());
    plan.evaluate(w, {2.0, 3.0, 5.0}, values, entries);

    // The first two outputs share a sweep. The third needs another.
    return plan.sweeps() == 2 &&
           entries == std::vector<double>{3, 2, 10, 1, 1} ? 0 : 1;
}
```

## Reading the result

Rows follow `finalize` order, including duplicate outputs. Columns follow
input declaration order. Both use zero-based indices. In the example the
three arrays are

| Array | Contents |
| --- | --- |
| `plan.rowOffsets()` | `{0, 2, 3, 5, 5}` |
| `plan.columnIndices()` | `{0, 1, 2, 0, 2}` |
| `entries` | `{3, 2, 10, 1, 1}` |

For each `k` in the half-open interval from `rowOffsets()[i]` to
`rowOffsets()[i+1]`, the derivative of output `i` with respect to input
`columnIndices()[k]` is `entries[k]`. Columns are strictly increasing in
each row. Omitted entries are zero. Constant outputs have empty rows and
unused inputs have no stored entries. A model without inputs still returns
every output value.

`nonzeros()` counts structural entries. A stored derivative can evaluate
to zero, for example at a stationary point or on the unused arm of a
[selection](selection.md). Analysis takes the union of both arms and
ignores the predicate. An input used only for a comparison adds no column.
Each evaluation still checks all forward values.

## Work and storage

With multiple outputs and at most 16 inputs, the planner can propagate
input dependencies in one forward pass. Each node uses a two-byte mask.
A selection takes the union of the two arms and ignores the predicate.
If an active choice between passive arms requires extra conflict checks,
the planner switches to the general algorithm. Single outputs and wider
graphs use that algorithm directly. It walks each output's ancestors
using a two-byte visit marker per node and a stack of 32-bit node indices.
Both algorithms write directly to CSR storage and release the dependency
table after construction. See the [planning benchmark](../benchmarks/preparation.md#sparse-planning).

Greedy coloring assigns each row to the first group with disjoint
input columns. Simultaneous unit seeds then recover each row's derivatives
from the same reverse sweep. The plan also separates rows with potentially
shared derivative paths through choices of literal values. This preserves
errors such as a singular square root even when the choice contributes
no input column.

`sweeps()` gives the number of reverse passes for successful replay after
one forward pass. A diagonal Jacobian needs one reverse pass. Dense
patterns can need as many passes as outputs. For such models, compare
against [the dense API](jacobian.md). For one prescribed input shock use
[a Jacobian-vector product](jvp.md).

Plan copies share the function, CSR indices and color groups. Each
concurrent call needs its own workspace. `workspaceBytes()` covers the
ordinary scalar value and adjoint buffers. Each reverse pass seeds the
selected nodes directly from its color group. Budget separately for the
plan, graph and caller buffers. Retain the plan while using references
to its index arrays. Reuse the workspace and pre-sized vectors for
allocation-free successful calls.

When one point needs many reverse passes, the optional
[parallel sparse evaluator](parallel.md#sparse-jacobians-at-one-point)
can distribute colors across threads sharing one set of forward values.

## Long graphs

Pass a workspace from a [CheckpointPlan](checkpoint.md) to use the same
CSR pattern, output order and groups with less storage on long graphs.

```cpp
// Continue the example above
const af::CheckpointPlan blocks(f, 2);
auto scratch = blocks.createWorkspace();
plan.evaluate(scratch, {2.0, 3.0, 5.0}, values, entries);
```

The sparse plan and the workspace must refer to the same immutable
function. A copy of the function works. A separate recording, optimized
function or newly deserialized copy requires a matching plan. The
workspace can use any block size, and can also serve the checkpointed
dense Jacobian and gradient operations.

Each evaluation saves the block boundaries once. All colors reuse these
boundaries, reconstructing local primal values as needed. A color can
skip reconstructing blocks with no incoming adjoint. Budget
`blocks.workspaceBytes()` for scratch and `blocks.mappingBytes()` for one
shared slot map, in addition to the function, CSR plan and caller buffers.
The [parallel pool](parallel.md#sparse-jacobians-at-one-point) can also
share checkpoints across workers. Large live sets and many reverse sweeps
can favor ordinary storage. Measure the [tradeoff](../benchmarks/parallel_sparse.md#long-projection)
on your model.

## Validation and recovery

Pass three distinct vectors, even for empty buffers, sized to
`f.inputCount()`, `f.outputCount()` and `plan.nonzeros()` respectively.
An ordinary workspace belongs to its plan and copies of that plan.
An incompatible workspace, wrong vector size or aliased vector raises `std::invalid_argument`
before writing. A numerical failure replaces both destinations with
quiet NaNs. When a grouped reverse sweep fails, the method checks rows
in declaration order to report the same first failing output as the
dense Jacobian. The workspace remains reusable.
