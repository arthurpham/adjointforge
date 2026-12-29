# Batched Hessian-vector products

Use `HvpAccelerator` to compute the value, gradient and Hessian-vector product
of one selected output for each scenario. Each row has its own point and
direction. A direction can represent a market shock or a unit vector
selecting a Hessian column. The algorithm differentiates the reverse sweep
analytically with linear work and scratch per row.

Link `AdjointForge::Acceleration` and include `<adjointforge/hvp.hpp>`.
The optional [native compiler](acceleration.md) uses the same build and
per-model opt-in as first-order acceleration.

```cpp
#include <adjointforge/hvp.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input(), y = r.input();
    const auto f = r.finalize({x + y, x*x + x*y});
    const af::HvpAccelerator model(f, af::Backend::automatic, af::Compilation::jit);
    auto scratch = model.createWorkspace();

    constexpr std::size_t rows = 17;
    std::vector<double> points(2*rows, 3.0), directions(2*rows, 0.0);
    for (std::size_t i = 0; i < rows; ++i) directions[2*i] = 1.0;
    std::vector<double> prices(rows), gradients(2*rows), products(2*rows);
    model.evaluate(scratch, points, directions, rows, prices, gradients, products, 1);
    return prices[0] == 18 && gradients[0] == 9 && gradients[1] == 3 &&
           products[0] == 2 && products[1] == 1 ? 0 : 1;
}
```

## Layout and lifetime

For `n` inputs and `r` rows, supply contiguous row-major doubles. The last
argument selects a zero-based output for the whole call and defaults to zero.

| Buffer | Number of doubles |
| --- | ---: |
| Input points | r × n |
| Directions | r × n |
| Selected values | r |
| Gradients | r × n |
| Hessian-vector products | r × n |

The raw overload takes a `BatchView`, a `ConstBufferView` of directions
and two `BufferView` destinations. Its value buffer also holds just one
column. Inputs and directions are read-only and can share storage.
Destinations must be disjoint from all other buffers. All dimensions,
buffer sizes, addresses, output index and workspace compatibility are checked
before writing. The caller guarantees memory lifetime and allocation extent.

Prepare the plan and scratch once. Copies of the model share the plan.
Each concurrent call needs separate scratch created by that plan.
To split a large batch across CPU cores, use a
[ParallelHvpEvaluator](parallel.md#second-order-scenarios) with the same
plan. It keeps one workspace per worker and shares the generated code.
The ordinary evaluation path reuses its buffers. `workspaceBytes()` reports
logical storage in 64-bit bytes. With N nodes and SIMD width W the four
sweeps require `32 * N * W` bytes plus `16 * W` for native code constants
when present. Scalar execution uses `32 * N`. Partial blocks and retries
reuse the two packed adjoint arrays. The next SIMD block clears these
arrays before its reverse sweeps. Plan data, allocation overhead and
caller buffers are separate.

## Reuse the compiled sweeps

Applications that also need ordinary gradients or Jacobian-vector products
can prepare the HVP plan once. The following handles share the program,
CPU selection, math mode and all generated code.

```cpp
const auto first = model.firstOrder();
const auto directional = model.jvp();
auto batch = first.createWorkspace();
auto dual = directional.createWorkspace();
```

`firstOrder()` returns an [Accelerator](acceleration.md) for all values,
selected gradients or weighted gradients. `jvp()` returns a
[JvpAccelerator](jvp.md) for all values and directional derivatives.
Creating either handle is allocation-free. Both can outlive the original
plan and work with the [parallel evaluators](parallel.md).

Use a separate workspace of the corresponding type for each concurrent
call. Each workspace stores only the data its operation needs. Repeated
calls to the same accessor on the same plan can reuse a workspace.
An independently prepared plan has a separate workspace identity.

Count `codeBytes()` **once** across the handles. Each reports the size of
the entire shared plan, and `compiled()` describes that plan. Use
`compiledJvp()` for native tangent coverage. A failed HVP compilation
leaves both handles on the same interpreter. When only a first-order
operation is needed, a standalone plan can compile less code and may
still fit the code budget. See the [startup benchmark](../benchmarks/jit_compile.md#sharing-one-plan).

## Execution and numerical behavior

SSE2, AVX2 and AVX-512 evaluate independent rows in parallel. The compiler
can generate native regions in all four sweeps. The directional and
differentiated reverse passes both support addition, subtraction,
multiplication, negation and division by a passive denominator. The product
rule accumulates both terms for repeated operands.

The compiler also generates tangents for `exp`, `log`, `log1p`, `sqrt` and
`tan`. An active exponential with argument at or below -700 or an active
square root of zero switches that block to checked reverse and tangent
rules. For a dense Hessian, the same check applies to all column groups.
The differentiated reverse sweep uses packed formulas for common cases
of `exp`, `log`, `log1p` and `sqrt`. If an intermediate loses range, the
affected operation can use scaled lane-wise derivatives.

`compiled()` reports any native region. `compiledHvp()` specifically
reports a native tangent or differentiated reverse region. For example,
a single exponential can have a native tangent, while a reciprocal with
an active denominator can have just a native forward region.
`codeBytes()` covers all emitted regions. The code budget, CPU and operating
system checks still apply. If the combined program exceeds 16 MiB, the plan
falls back to the interpreter. The scalar backend and final partial group
use the [single-scenario implementation](second_order.md).

Inputs and directions must be finite. All forward values must be valid.
The same branch and tie conventions as scalar replay apply. A packed
failure retries the affected group in row order, including for singular
derivatives on an unused branch. If a row really fails, earlier rows remain
valid and all three destinations are filled with quiet NaNs from that row
to the end. Exceptions can allocate during error handling. Scratch is
reusable after failure.

The [batch benchmark](../benchmarks/hvp.md) checks every component
against direct pricing and risk formulas for tracking variance, coupon
bonds and realized volatility.

## Dense Hessian at a single point

Call `hessian` on the same plan and workspace to compute every second
partial of one output. Supply one input vector of length `n` and a distinct
pre-sized destination of length `n * n`. Check the square against the
vector's capacity before allocating it, especially on 32-bit hosts.
For the two-input example above, the following call writes `{2, 1, 1, 0}`.

```cpp
std::vector<double> matrix(4);
model.hessian(scratch, {3.0, 3.0}, matrix, 1);
```

The layout is row-major. Entry `i * n + j` is the derivative of gradient
component `i` with respect to input `j`. The accelerator broadcasts the
point, evaluates values and first-order adjoints once, then computes a
group of columns in parallel. Each SIMD lane holds one basis direction.
The last group writes only valid columns. No identity matrix or additional
per-column workspace is needed. The scalar backend uses `SecondOrder`.

A numerical failure retries the matrix with the scalar path. If that
fails, all entries become quiet NaNs, including any columns completed
before the failure. Preflight errors leave the matrix intact. The
[basket benchmark](../benchmarks/dense.md) checks an entire 33-by-33
matrix against independent formulas.
