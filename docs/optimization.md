# Optimize a recorded function

Finalizing a recording always discards unused operations. For models with
repeated subexpressions, an optional second pass can reduce workspace memory
and replay cost. Include `<adjointforge/optimize.hpp>` and run it once, outside
the scenario loop.

```cpp
#include <adjointforge/optimize.hpp>
#include <iostream>

int main() {
    adjointforge::Recorder r;
    auto x = r.input();
    auto scale = r.constant(2.0) * r.constant(3.0);
    auto original = r.finalize({scale * exp(x), exp(x) + 1.0});
    auto reduced = adjointforge::optimize(original);
    std::cout << original.nodeCount() << " -> " << reduced.nodeCount() << '\n';
    auto w = reduced.createWorkspace();
    w.setInputs({0.0});
    reduced.forward(w);
    reduced.reverse(w, {1.0, 1.0});
    std::cout << w.value(0) << " " << w.value(1) << " " << w.gradient(0) << '\n';
}
```

The example reduces nine nodes to six. At zero its outputs are six and two,
and the derivative of their sum is seven. The original function and its
workspaces are unaffected. Make a separate workspace for the new function.

## What changes

- Arithmetic on constants runs during optimization. Domain failures in those
  expressions are reported immediately. All inputs and outputs retain their
  original order and multiplicity.
- Identical operations on the same ordered arguments share a node. Constants
  use exact equality and preserve the sign of zero. Operators are never
  reordered. Both arms of a recorded selection are still evaluated.
- Reverse accumulation order can change. In particular, contributions to a
  shared expression combine before propagation. Cancellation, overflow and
  singular derivatives may behave differently. Validate values and gradients
  against the original on representative inputs before enabling optimization.
- Preprocessing uses temporary storage proportional to the graph size. A
  model with little repetition may see no savings. Compare node counts,
  measure preprocessing separately and budget for both snapshots during
  setup, especially on 32-bit systems. Two buffers of doubles per workspace
  cost approximately 16 bytes per retained node.

## Optimization memory

The optimizer identifies repeated expressions by their first occurrence
in the source. It stores indices in a lookup table and releases the table
before allocating the exact size of the result. Folding computes each
constant operation once, including callbacks. Literal leaves use their
source storage. Other constant values use pages of 256 doubles, allocated
only for pages containing those operations.

For a large model with no constant computations, estimate temporary
memory using the following quantities.

- Let `N` be the original node count and `R` the reduced node count.
- Both passes retain `4 × N` bytes of indices and `N` bits for reachability.
- The first pass adds about six bytes per non-input node for the table.
- The second pass adds `24 × R` bytes for the result.

Budget for the larger pass, the original function, outputs, any constant
pages, callback ownership and allocator overhead. For example, optimizing
a million distinct active nodes needs about 28.1 MB beyond the original
function, including the 24 MB result. See the [preparation benchmark](../benchmarks/preparation.md)
for workloads with different amounts of repetition and folding.

## Reserve recording storage

For a fixed loop or a model that is repeatedly recorded, call
`reserveNodes` once before the loop to avoid growing the node buffer in
several allocations. An estimate can come from an earlier recording.

```cpp
adjointforge::Recorder r;
constexpr std::size_t steps = 100000;
r.reserveNodes(1 + 3*steps);
auto x = r.input(), y = x;
for (std::size_t i = 0; i < steps; ++i) y += x * 0.5;
const auto f = r.finalize(y);
```

Each iteration adds a literal, a product and a sum. `r.nodeCount()`
includes all recorded inputs, constants and operations, even those later
pruned. `r.nodeCapacity()` reports how many nodes fit in the current
buffer. Finalizing with passive outputs leaves both counts unchanged.

A reservation sets a minimum capacity. Smaller requests leave storage
unchanged and larger models can continue growing. Scalar handles and
existing functions remain valid across reallocation. Requests beyond
the graph or container limit throw `std::length_error` before conversion
to the platform size type. An unavailable allocation may still throw
`std::bad_alloc`. Account for captures and rule storage separately.

Recording each scalar operation checks room for its literal operands and
the operation itself before adding any nodes. If allocation or a node
limit interrupts that operation, the node count and previously recorded
handles stay valid. A failed operation also releases any new callback
captures it would have held. The buffer capacity can grow. Earlier
successful operations in the same expression stay recorded. For example,
in `a + b*0.5` the product may already have succeeded when the sum fails.

## Snapshot memory

`finalize` scans through the last selected recorded node and uses a 32-bit
slot per node in that prefix for both reachability and remapping. Later
inputs still appear in the signature. A passive output such as the zero
in `r.finalize({price, 0.0})` is appended directly to the new snapshot
without copying or changing the recording. Each occurrence gets its own
literal node, including signed zeros.

The [graph preparation benchmark](../benchmarks/preparation.md) reports
additional heap use and time for full and partial snapshots, loading and
optimization. For a graph with one million nodes and few outputs, a full
snapshot needs about 28 MB beyond the existing recording, including the
24 MB retained by the new function. Allow separate space for user-defined
callbacks and output indices.

## Transfer a recording

Use `finalizeAndReset` when you have chosen the last outputs of a
recording. It accepts a scalar, an initializer list or a vector just like
`finalize`. It returns an independent function with the same nodes, input
order, output order, callbacks and derivatives as that snapshot.

```cpp
adjointforge::Recorder r;
constexpr std::size_t steps = 100000;
r.reserveNodes(2 + steps);
const auto rate = r.input();
auto total = rate;
for (std::size_t i = 0; i < steps; ++i) total += rate;
const auto model = r.finalizeAndReset({total, -0.0});
const auto fresh = r.input(); // Starts a separate recording
const auto square = r.finalize(fresh*fresh);
```

On success the recorder is empty. Earlier snapshots and passive scalar
literals remain valid. Recorded handles from the old graph are retired.
Trying to record a new operation with them throws `std::logic_error`.
Mixing recordings, including passing a retired handle back to the recorder,
throws `std::invalid_argument`. Validation and allocation failures leave
the recording available for further use or retry. Give the recorder and
its handles exclusive access during transfer.

The result can take ownership of the existing node allocation when it
fits, including one extra node per passive output. Reserve that space
before recording. For a live sequence with all inputs declared first,
the transfer needs no temporary array indexed by node. Pruning interior
operations or moving later inputs to the front can require four bytes
per node through the last selected result. Transfer still allocates
output indices, callback ownership and a fresh recorder.

If the buffer is too small or holds more than about twice the number of
required nodes, the function allocates a suitably sized buffer and returns
the old one to the allocator. This avoids keeping an oversized recording
for a small result. For several snapshots of one recording, use `finalize`
until the last one. Compare the [two layouts](../benchmarks/preparation.md#recording-transfer)
under representative memory pressure.

## Size limits

The recorder and the finalized program each store nodes in a contiguous
vector. On the supported targets a node takes 24 bytes. Each operand slot
stores a checked 32-bit index. A recording accepts at most 4,294,967,295
nodes. The graph rejects a larger index with `std::length_error` before
conversion. Vector limits or available memory will usually be reached
earlier. In particular, a 32-bit process has a much smaller address space.

For one million retained nodes, budget about 24 MB for the program plus
16 MB per workspace. This excludes vector spare capacity, output indices,
allocation overhead, recording and temporary optimization storage. Destroy
the recorder and any remaining handles after finalization to release the
recording, then share the immutable function across workers.
