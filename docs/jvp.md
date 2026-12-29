# Jacobian-vector products

Use `f.jvp(w, direction, result)` after a successful `f.forward(w)` to
compute the directional derivative of every output. For inputs moving
as `x + t * direction`, the result gives the first-order rates of change
at `t = 0` without building the dense Jacobian.

```cpp
#include <adjointforge/adjointforge.hpp>
#include <iostream>
#include <vector>

int main() {
    adjointforge::Recorder recorder;
    auto x = recorder.input();
    auto y = recorder.input();
    const auto f = recorder.finalize({x * y, x + 2.0 * y});
    auto w = f.createWorkspace();
    w.setInputs({3.0, 5.0});
    f.forward(w);

    const std::vector<double> direction{2.0, -1.0};
    std::vector<double> result(f.outputCount());
    f.jvp(w, direction, result);
    std::cout << result[0] << " " << result[1] << '\n'; // 7 0
}
```

Provide distinct vectors. The direction has one finite entry per input,
in declaration order. Use an empty direction for a function with no inputs.
Size the result to the number of outputs in `finalize` order. A successful
call overwrites every result entry, allocates no memory and preserves
`w.value(i)`. It invalidates any previous gradient. Reuse the forward values
for another direction or call `f.reverse(w, weights)` to compute the
transpose product with one weight per output.

At a branch boundary, the library uses the branch selected during the forward
pass. Comparisons contribute no derivative, and `min` and `max` select the
first operand at ties. Both arms still need valid forward values.

The result vector stays unchanged on failure. Incorrect lengths, aliasing
and incompatible workspaces raise `std::invalid_argument`. Missing forward
values raise `std::logic_error`. Nonfinite directions and a nonzero tangent
through an active `sqrt(0)` raise `std::domain_error`. A zero tangent through
`sqrt(0)` contributes zero.

## Batch evaluation with SIMD and JIT

To compute all prices and one directional derivative per price across a
batch, link `AdjointForge::Acceleration`. Use a `JvpAccelerator` when each
scenario has one input shock and many outputs. The packed implementation
runs the primal and tangent sweeps without a reverse sweep or a dense
Jacobian.

```cpp
#include <adjointforge/jvp.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input(), y = r.input();
    const auto f = r.finalize({x*y, x+2.0*y});
    const af::JvpAccelerator model(f, af::Backend::automatic, af::Compilation::jit);
    auto w = model.createWorkspace();

    constexpr std::size_t rows = 17;
    std::vector<double> points(2*rows, 3.0), directions(2*rows, -1.0);
    for (std::size_t i = 0; i < rows; ++i) directions[2*i] = 2.0;
    std::vector<double> prices(2*rows), tangents(2*rows);
    model.evaluate(w, points, directions, rows, prices, tangents);
    return prices[0] == 9 && tangents[0] == 3 && tangents.back() == 0 ? 0 : 1;
}
```

All buffers use row-major doubles. Points and directions each have
`inputCount()` columns. Prices and tangents each have `outputCount()`
columns in the order of `finalize`, including duplicates. The
[raw overload](batch.md#caller-owned-arrays) takes a `BatchView`,
a `ConstBufferView` of directions and a `BufferView` of tangents.
The two read-only buffers can share storage. Destinations must be disjoint
from each other and the inputs.

Prepare a workspace per concurrent caller. Plan copies share native code.
For N nodes and W lanes, `workspaceBytes()` reports `16 * N * W` bytes
plus `16 * W` for two native constants when present. Scalar execution
uses `16 * N`. A partial block or scalar retry reuses the packed value
array, leaving passive tangent zeros intact. `compiled()` reports any native region,
while `compiledJvp()` reports a native tangent region. Operations without
native code use packed or lane-wise rules. A failed vector group runs again
in scalar row order to distinguish a genuine numerical error from an
unused singular path. Validation failures leave outputs intact. A numerical
failure preserves earlier rows and sets both destinations to quiet NaNs
from the failing row onward.

A [ParallelJvpEvaluator](parallel.md#forward-mode-scenarios) can split large
batches over CPU cores with the same plan.

Use [`cache.getJvp`](cache.md) to reuse prepared plans across requests,
or [`tuneJvp`](tuning.md) to measure available backends on representative
scenarios. The [bond strip benchmark](../benchmarks/jvp.md) verifies 63
outputs and their directional derivatives per scenario.
