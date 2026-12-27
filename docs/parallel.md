# Parallel batch evaluation

Use a `ParallelEvaluator` when one model processes many independent rows and
your host application has spare CPU capacity. It uses the same
[acceleration library](acceleration.md), supports the scalar backend and
shares any generated code between workers. CMake propagates the platform
thread dependency through `AdjointForge::Acceleration`.

```cpp
#include <adjointforge/parallel.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder recorder;
    auto x = recorder.input();
    const af::Accelerator model(recorder.finalize(x * x),
                                af::Backend::automatic, af::Compilation::jit);
    af::ParallelEvaluator pool(model, 4);
    std::vector<double> inputs(4099, 3.0), prices(4099), gradients(4099);
    pool.evaluate(inputs, inputs.size(), prices, &gradients);
    return prices.back() == 9.0 && gradients.back() == 6.0 ? 0 : 1;
}
```

## Choosing a worker count

Four workers mean the calling thread and three persistent background
threads. The count must be positive. Passing 1 runs on the caller alone.
The pool prepares one workspace per worker during construction and retains
the model even if the original accelerator is destroyed. Reuse it across
calls. Budget for thread stacks, scheduling and the buffers reported by
`model.workspaceBytes(mode)` per worker. For price-only requests, construct
the evaluator with `af::WorkspaceMode::valuesOnly` as its third argument.

The optional fourth argument sets a positive minimum number of rows per
worker, defaulting to 256. The evaluator rounds this up to a whole SIMD
block and keeps small batches on the caller. It splits whole blocks into
contiguous ranges and assigns the final partial block to the last worker.
The result uses the same row-major layout and optional gradient output
index as [ordinary batches](batch.md).

Use the [parallel benchmark](../benchmarks/parallel.md) to tune both the
count and the minimum on your production CPU. When the application already
parallelizes models, prefer a serial accelerator workspace per outer worker
to avoid oversubscribing the host.

## Ownership and failures

Evaluation is synchronous. Keep buffers alive and free of external writes
for the whole call. Calls on the same pool are serialized. Independent
pools can run concurrently and share the same accelerator. The pool is
movable. Finish all requests before moving or destroying it. Destruction
joins all background threads. Prepare and run the pool in the default
floating-point environment described in the acceleration guide.

Validation precedes dispatch. If several partitions encounter numerical
errors, the evaluator waits for workers to finish, preserves all rows before
the first failing row, fills that row and the rest of the batch with NaNs
and rethrows the exception from the earliest failed row. The next batch can
reuse the pool. If creating a background thread fails, already started
threads are joined before construction propagates the exception.
