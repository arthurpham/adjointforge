# Choosing a backend by measurement

The default [accelerator](acceleration.md) uses the widest available SIMD
backend. A narrower vector can run faster on a particular processor, model
or batch size. To measure that tradeoff, link `AdjointForge::Acceleration`
and tune once with representative inputs. Keep the winning plan for replay.

```cpp
#include <adjointforge/tuning.hpp>
#include <iostream>

int main() {
    namespace af = adjointforge;
    af::Recorder recorder;
    auto x = recorder.input();
    const auto f = recorder.finalize(x * x);
    std::vector<double> inputs(1027, 3.0), prices(1027), gradients(1027);
    af::TuningOptions options;
    options.compilation = af::Compilation::jit;
    options.maxWorkspaceBytes = 8u * 1024u * 1024u;
    auto result = af::tuneGradient(f, inputs, inputs.size(), 0, options);
    const auto& model = result.plan;
    auto scratch = model.createWorkspace();
    model.evaluate(scratch, inputs, inputs.size(), prices, &gradients);
    std::cout << af::backendName(model.backend()) << " JIT " << model.compiled() << '\n';
    return prices.back() == 9 && gradients.back() == 6 ? 0 : 1;
}
```

## Match the workload

Each tuning call accepts a finalized function, read-only vectors of doubles
and an optional final `TuningOptions` argument. The selected output defaults
to zero. Batch data follow the [row-major layout](batch.md).

| Call | Timed operation | Winning plan |
| --- | --- | --- |
| `tuneValues(f, inputs, rows)` | All prices with `WorkspaceMode::valuesOnly` | `Accelerator` |
| `tuneGradient(f, inputs, rows, output)` | All prices and one output's gradient | `Accelerator` |
| `tuneVjp(f, inputs, rows, seeds)` | All prices and weighted gradients | `Accelerator` |
| `tuneJvp(f, inputs, directions, rows)` | All prices and directional derivatives | `JvpAccelerator` |
| `tuneHvp(f, inputs, directions, rows, output)` | One price, gradient and Hessian-vector product per row | `HvpAccelerator` |
| `tuneHessian(f, point, output)` | Dense Hessian at one input point | `HvpAccelerator` |

For value-only replay, create the winning plan's workspace with
`model.createWorkspace(af::WorkspaceMode::valuesOnly)`. Each other operation
uses `model.createWorkspace()`. Workspaces belong to a specific plan. Copies
of the returned plan share the original code. You can also pass it to the
corresponding [worker pool](parallel.md). The measurements use one calling
thread and exclude pool scheduling.

To request a math policy, pass it after the options argument. For example,
`af::tuneGradient(f, inputs, rows, 0, options, af::MathMode::vectorExp)`
asks all candidates to use the
[optional SIMD exponential](acceleration.md#optional-simd-exponential).
The scalar reference still uses standard math. A disagreement outside
the validation tolerance stops tuning. Default options retain standard math.

## How selection works

1. Check dimensions and evaluate the scalar reference. Provide at least one
   batch row, even for a constant model. A domain or overflow error in the
   reference propagates before any JIT request.
2. Consider scalar, SSE2, AVX2 and AVX-512 in order. Skip unavailable
   backends and batch widths that cannot fill one vector. A dense Hessian
   can use a partial SIMD group. A zero-input Hessian uses scalar only.
3. By default, measure interpreted plans only. Setting `compilation` to
   `Compilation::jit` also tests generated code where available, immediately
   after the interpreter for each width. A JIT request that falls back to
   interpretation contributes no duplicate entry.
4. Warm each plan, then double the calls per sample until a sample lasts
   at least 50 microseconds or the count reaches 1,024. Measure seven samples
   with a steady clock. Check every returned component after warm-up and each
   sample against scalar replay with tolerance `1e-12 * (1 + abs(reference))`.
   A mismatch raises `std::runtime_error`. Setup, allocation and result checks
   are outside the timed interval.
5. The first minimum median wins. Each entry in `result.timings` gives the
   backend, actual compilation mode, logical workspace bytes, generated code
   bytes, repetitions per sample and median nanoseconds per **whole call**.
   Divide by the row count for a batch cost per scenario.

The tuner keeps one execution workspace at a time. `maxWorkspaceBytes` limits
that workspace for each candidate. A cap below the scalar requirement raises
`std::length_error`. Also budget for two copies of the output buffers, the
input data, graph, code pages and temporary compiler storage. A size estimate
cannot guarantee that enough memory is available, particularly on Win32.

Tuning does not change automatic dispatch or populate the plan cache. Run it
during preparation, outside latency-sensitive requests, and repeat when the
hardware, graph, output, data distribution or batch size changes. Results
can vary with CPU load. Compare setup cost with expected reuse using the
[annual bond benchmark](../benchmarks/tuning.md).
