# AdjointForge

A C++17 library for forward- and reverse-mode automatic differentiation.
Record a numerical model once, then evaluate values and first and second derivatives
at new inputs. The double-precision core is header-only. An optional
[compiled extension](docs/acceleration.md) dispatches batches to SSE2,
AVX2 or AVX-512 at runtime with scalar fallback. It also offers opt-in
just-in-time compilation of arithmetic in first- and second-order sweeps.
[Reusable worker pools](docs/parallel.md) can split batches of values,
gradients and Hessian-vector products across CPU cores while sharing a
single compiled model. A [bounded cache](docs/cache.md)
can retain first- and second-order plans across requests.

[Installation and CMake](docs/installation.md) · [Downloads and releases](docs/releases.md) · [Package compatibility](docs/package-compatibility.md) · [Integration guide](docs/integration.md) · [MIT license](LICENSE)

The 0.1.0 development snapshot targets Windows x86, Windows x64 and Linux x64.
The [API stability policy](docs/api-stability.md) covers source compatibility,
binary rebuilds and saved graphs. Pin the source revision when integrating a model.

- [Unary math](docs/math.md), [binary math](docs/binary.md) and [conditional payoffs](docs/selection.md)
- [Calling recorded functions](docs/composition.md) with multiple inputs and outputs
- [User-defined functions](docs/custom.md), [portable callback IDs](docs/registry.md) and [call strip benchmark](benchmarks/custom.md)
- [Directional derivatives](docs/jvp.md), [Jacobians](docs/jacobian.md) and [batch evaluation](docs/batch.md)
- [Parallel sparse Jacobians](docs/parallel.md#sparse-jacobians-at-one-point) and [issuer curve benchmark](benchmarks/parallel_sparse.md)
- [Sparse Jacobians](docs/sparse.md) and [weekly curve benchmark](benchmarks/sparse.md)
- [Batched directional derivatives](docs/jvp.md#batch-evaluation-with-simd-and-jit) and [bond strip benchmark](benchmarks/jvp.md)
- [Measured backend selection](docs/tuning.md) and [bond benchmark](benchmarks/tuning.md)
- [SIMD logarithms and normal distributions](docs/vector-math.md) and [option pricing benchmark](benchmarks/vector_math.md)
- [Optional SIMD exponential](docs/acceleration.md#optional-simd-exponential) and [discounting benchmark](benchmarks/vector_exp.md)
- [Fused multiply-add](docs/acceleration.md#fused-multiply-add) and [polynomial benchmark](benchmarks/fused.md)
- [SIMD reverse memory](docs/acceleration.md#packed-reverse-storage) and [projection benchmark](benchmarks/packed_reverse.md)
- [JIT construction benchmark](benchmarks/jit_compile.md)
- [Financial benchmarks](benchmarks/finance/README.md) for multi-curve risk, swaption calibration, CVA, Bermudan exercise and a mixed portfolio
- [Run the acceleration benchmark suite](benchmarks/README.md#run-the-acceleration-suite)
- [Batched second derivatives](docs/hvp.md) with [portfolio, bond and volatility benchmarks](benchmarks/hvp.md)
- [SIMD Hessian columns](docs/hvp.md#dense-hessian-at-a-single-point) and [geometric basket benchmark](benchmarks/dense.md)
- [Hessian-vector products and dense Hessians](docs/second_order.md) and [curve risk benchmark](benchmarks/second_order.md)
- [Caller-owned C++ arrays](docs/batch.md#caller-owned-arrays) and [parallel evaluation](docs/parallel.md)
- [Loop reduction](docs/reduction.md) with shared inputs, generated scenarios and [summed gradients](benchmarks/reduction.md)
- [Compact aggregation](docs/reduction.md#compact-aggregation) of moments, products and empirical distributions
- [Streaming Monte Carlo](benchmarks/monte_carlo.md) with pathwise option sensitivities
- [Volatility swaps](benchmarks/transforms.md) across SIMD widths and JIT modes
- [Wide portfolio reports](benchmarks/tiles.md) with repeated output columns
- [C++17 pricing library example](examples/portfolio/README.md) with a standard-library public header
- [Portfolio sensitivities](docs/batch.md#portfolio-gradients-with-one-reverse-sweep-per-row) and [multi-output benchmarks](benchmarks/portfolio.md)
- [Saving and loading models](docs/serialization.md), [application-owned buffers](docs/serialization.md#application-owned-buffers) and [reusing compiled plans](docs/cache.md)
- [Compact values and directional derivatives](docs/compact.md),
  [checkpointed gradients and Hessian-vector products](docs/checkpoint.md),
  [dense derivative matrices](docs/checkpoint.md#dense-matrices),
  [worker pools](docs/parallel.md#large-graphs) and a [large projection benchmark](benchmarks/compact.md)
- [Ten-million-node payment projection](docs/large_graph.md) with a custom loss and independent derivative checks
- [Reusing a compiled block](docs/repeated.md) for the same projection with bounded graph storage
- [Graph optimization](docs/optimization.md) and [performance measurement](benchmarks/README.md)

## Use one calculation for pricing and risk

```cpp
#include <adjointforge/adjointforge.hpp>
#include <cmath>
#include <iostream>

namespace af = adjointforge;

template<class T>
T payment(T cash, T rate) {
    using std::exp;
    return cash * exp(-rate * 2.0);
}

int main() {
    af::Recorder recorder;
    auto cash = recorder.input();
    auto rate = recorder.input();
    auto pv = payment(cash, rate);
    const auto model = recorder.finalize(pv);
    auto w = model.createWorkspace();

    for (double r : {0.05, 0.01}) {
        w.setInputs({100.0, r});
        model.forward(w);
        model.reverse(w);
        std::cout << payment(100.0, r) << " " << w.value()
                  << " " << w.gradient(1) << '\n';
    }
}
```

At 5%, both prices are about 90.4837. The derivative with respect to the
annual rate is about -180.967 per unit of decimal rate. A one basis point
increase changes the price by approximately -0.0181.

## Integrate with a C++ library

Link the installed package privately if your public API uses ordinary C++ types.

```cmake
find_package(AdjointForge 0.1 CONFIG REQUIRED)
target_link_libraries(pricing PRIVATE AdjointForge::AdjointForge)
```

- **Record** with `Recorder::input()`, doubles and `Scalar` arithmetic. Use
  `using std::exp;` and call `exp(x)` so overload resolution works with both
  doubles and active scalars. Each scalar keeps its recording alive. Use one
  thread per recorder. Mixing recordings throws `std::invalid_argument`.
  [Reserve recording storage](docs/optimization.md#reserve-recording-storage)
  to reduce allocation peaks when the graph size is predictable.
- **Finalize** a nonempty output list. The resulting `Function` owns an immutable
  snapshot. It remains valid when the recorder is extended or destroyed. Unused
  operations are discarded. All inputs retain declaration order, including
  unused inputs whose gradients are zero. For the last snapshot of a large
  recording, [transfer its storage](docs/optimization.md#transfer-a-recording)
  with `finalizeAndReset`. This retires its previous scalar handles.
- **Replay** on one `Workspace` per worker. Copies of the function share the
  program. Never mutate a workspace concurrently. Each workspace reserves two
  buffers of `nodeCount()` doubles. Successful prepared passes use no heap
  allocation. The arrays can be large on 32-bit hosts.
- **Compatibility** with the original API is retained through `Tape`,
  `Tape::Var`, member `exp()` and `log()`, and `tape.evaluate(output, inputs)`.
  This convenience call builds a snapshot and workspace on each invocation.

## Several outputs from one forward pass

With the same recorder and variables as above, use the following to differentiate
a single output or a weighted sum. Every reverse pass resets the adjoints.

```cpp
const auto f = recorder.finalize({pv, cash - pv});
auto workspace = f.createWorkspace();
workspace.setInputs({100.0, 0.05});
f.forward(workspace);
f.reverse(workspace, 1);          // gradient of the second output
f.reverse(workspace, {2.0, 1.0}); // gradient of 2 * pv + (cash - pv)
```

For a single input shock across all outputs, use a [directional derivative](docs/jvp.md).
Use a [dense Jacobian](docs/jacobian.md) when every output derivative is needed.
If each output uses a small subset of inputs, a [sparse Jacobian](docs/sparse.md)
can share reverse sweeps across outputs and store only structural entries.
A weighted reverse sweep is cheaper for the sensitivity of a single portfolio total.

Indices are zero-based. `reverse(w)` selects output zero. Braces specify
one seed per output. Inputs and seeds can also be supplied as a
`std::vector<double>` or a pointer plus count. The caller retains the buffers.
A successful forward pass makes `value(i)` available. A successful reverse pass
makes `gradient(j)` available. Setting inputs invalidates both. A failed
reverse pass leaves forward values available for a retry with valid seeds.

## Numerical contract

This is a development version. Validate the model on representative data
before deployment. Use ordinary IEEE floating-point semantics. Avoid
`-ffast-math` and `/fp:fast`, which can invalidate finite checks.

| Condition | Exception |
| --- | --- |
| Wrong buffer size, missing outputs or incompatible workspace | `std::invalid_argument` |
| Operation out of sequence or stale result | `std::logic_error` |
| Invalid output or input index | `std::out_of_range` |
| Nonfinite input, seed or constant, invalid math domain, division by zero | `std::domain_error` |
| Infinite computed value or adjoint | `std::overflow_error` |

Only selected outputs and their dependencies are evaluated. All selected outputs
must be in domain, even if a reverse seed is zero. Underflow and cancellation can
still lose precision. Fixed C++ loops are unrolled during recording. Changing
the calculation structure requires recording a new function.

## Pricing example and benchmarks

The [Black–Scholes model](examples/option_model.hpp) uses one formula for
plain doubles and recorded inputs. The [example](examples/black_scholes.cpp)
computes call and put prices and their sensitivities in two reverse sweeps.
The tests compare with analytical Greeks and put–call parity.

```sh
cmake -S . -B build -DADJOINTFORGE_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target adjointforge_options
./build/adjointforge_options
```

With Visual Studio, run `.\build\Release\adjointforge_options.exe`.
The [discounted cash flow benchmark](benchmarks/README.md) measures recording,
replay and finite differences for a curve with 32 independent rates.

## Port a model incrementally

A default-constructed `Scalar` holds zero. A finite double converts to a
passive scalar that can be used in any recording. This lets generic models
initialize containers and accumulators naturally.

```cpp
template<class T>
T total(const std::vector<T>& cashflows) {
    return std::accumulate(cashflows.begin(), cashflows.end(), T{});
}
```

Include `<vector>` and `<numeric>` for this example. The accumulator type
is important. Starting with `0.0` would force a double accumulator and lose
derivatives, so conversion from a scalar back to double is intentionally
unavailable. Arithmetic on passive values runs immediately. Operations involving
a recorded input or a recorder-bound constant are recorded. Assigning a double
to an active variable replaces the handle with a passive value.
