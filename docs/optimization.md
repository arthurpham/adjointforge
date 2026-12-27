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
