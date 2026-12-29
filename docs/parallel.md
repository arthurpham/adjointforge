# Parallel evaluation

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
`model.workspaceBytes(mode)` per worker plus `model.mappingBytes()` once
for the [shared reverse map](acceleration.md#packed-reverse-storage).
For price-only requests, construct
the evaluator with `af::WorkspaceMode::valuesOnly` as its third argument.

For SIMD batch, JVP and HVP plans, construction allocates the numeric
buffers. The thread that first uses a workspace initializes its scratch.
This can leave pages for idle workers outside the resident set and
lets the OS place fresh pages near the processor doing the work.
Allocator reuse and OS policy affect both. Keep the full
`workspaceBytes()` budget even if the first batch is small. A worker
retains its pages for reuse.

For latency-sensitive requests, warm up with the largest intended worker
count and the full set of requested derivatives. Include at least the
rounded minimum number of rows per worker. New workers can otherwise pay
page faults during a later request. The
[pool benchmark](../benchmarks/peak.md#activating-workers)
measures pool construction, first use and steady-state calls separately.

The optional fourth argument sets a positive minimum number of rows per
worker, defaulting to 256. The evaluator rounds this up to a whole SIMD
block and keeps small batches on the caller. It assigns contiguous chunks
of whole blocks, with any scalar tail in the final chunk. The result uses
the same row-major layout and optional gradient output index as
[ordinary batches](batch.md).

The caller starts the first chunk. Only participating threads receive
a request. An awake worker can take it directly. If a worker is still
asleep when the caller finishes its own work, the caller can claim that
pending chunk and use its assigned workspace. Once the worker has
claimed the request it runs to completion. Workers can take more work
from the same batch, which helps when some rows are more expensive. A batch
has at most eight chunks per active worker on average, with at least the
rounded minimum per chunk when running in parallel. Keep callbacks safe
for concurrent use and independent of which worker handles each row.

Between calls, x86 workers briefly poll for a new request using up to
512 processor pause instructions, then sleep on a condition variable.
The caller uses the same bounded wait for completion. This can spend
some CPU time to reduce latency on repeated short requests. Benchmark
with the intended application load, including competing threads. The
[worker benchmark](../benchmarks/workers.md) isolates dispatch and
uneven row costs. The separate [burst benchmark](../benchmarks/workers.md#requests-after-an-idle-gap)
compares the first request after a short pause and the next seven
requests. Check both cases when tuning a service.

Use the [parallel benchmark](../benchmarks/parallel.md) to tune both the
count and the minimum on your production CPU. When the application already
parallelizes models, prefer a serial accelerator workspace per outer worker
to avoid oversubscribing the host.

## Large graphs

Pass a [ValuePlan](compact.md) or a [CheckpointPlan](checkpoint.md) to
distribute independent scenarios while sharing the graph and its slot map.
Link `AdjointForge::Acceleration` for the worker threads. These plans
process whole scalar rows. The third constructor argument sets a positive
minimum row count per worker. It defaults to one since even a single
scenario can involve hundreds of thousands of operations.

| Pool | Prepared plan | Results per row |
| --- | --- | --- |
| `ParallelEvaluator` | `ValuePlan` | All values |
| `ParallelEvaluator` | `CheckpointPlan` | All values, optionally a selected gradient or weighted VJP |
| `ParallelJvpEvaluator` | `ValuePlan` | All values and directional derivatives |
| `ParallelHvpEvaluator` | `CheckpointPlan` | One value, its gradient and Hessian-vector product |

This example evaluates the second output's Hessian times the direction
`3` at each input point.

```cpp
#include <adjointforge/parallel.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input(), y = x;
    for (int i = 0; i < 10000; ++i) y = y + x;
    const af::CheckpointPlan plan(r.finalize({y, y*x}));
    af::ParallelHvpEvaluator pool(plan, 4);
    constexpr std::size_t rows = 32;
    std::vector<double> points(rows, 2), directions(rows, 3);
    std::vector<double> values(rows), gradients(rows), products(rows);
    pool.evaluate(points, directions, rows, values, gradients, products, 1);
    return products.back() == 60006 ? 0 : 1;
}
```

All row pools report the total scratch across configured workers through
`pool.workspaceBytes()`. Count `plan.mappingBytes()` once, even if a JVP or
value pool also uses `plan.valuePlan()`. Budget separately for the common
graph, caller buffers, thread stacks and synchronization. A value-only
pool rejects gradient and VJP requests before writing any results.

The [projection benchmark](../benchmarks/compact.md#parallel-replay)
compares one and four workers for each operation. See the ownership and
failure rules below, including for exceptions from custom functions.

## Forward-mode scenarios

A `ParallelJvpEvaluator` splits a batch of points and directions among
workers. Pass a [JvpAccelerator](jvp.md#batch-evaluation-with-simd-and-jit),
a positive worker count and an optional minimum number of rows per worker
(default 256). Use the same vectors or views as `JvpAccelerator::evaluate`,
omitting the workspace. Each worker owns a workspace and shares the
prepared plan. The output value and tangent arrays both have one column
per recorded output.

```cpp
af::ParallelJvpEvaluator pool(model, 4);
pool.evaluate(points, directions, rows, prices, tangents);
```

## Second-order scenarios

Use a `ParallelHvpEvaluator` to return a value, a gradient and a
[Hessian-vector product](hvp.md) for each row. This pool shares the
prepared second-order plan, including native code. Budget for
`model.workspaceBytes()` per worker. The third argument sets the minimum
rows per worker and defaults to 256.

```cpp
#include <adjointforge/parallel.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder recorder;
    auto x = recorder.input();
    const af::HvpAccelerator model(recorder.finalize(x * x),
                                   af::Backend::automatic, af::Compilation::jit);
    af::ParallelHvpEvaluator pool(model, 4);
    constexpr std::size_t rows = 4099;
    std::vector<double> inputs(rows, 3.0), directions(rows, -2.0);
    std::vector<double> prices(rows), gradients(rows), products(rows);
    pool.evaluate(inputs, directions, rows, prices, gradients, products);
    return prices.back() == 9 && gradients.back() == 6 && products.back() == -4 ? 0 : 1;
}
```

The vector and raw buffer overloads take the same arguments as
`HvpAccelerator::evaluate` with the workspace omitted. Validation checks
overlap across the entire batch before dividing it among workers. A
numerical failure invalidates the suffix in all three destinations.
For a dense Hessian at one point use `HvpAccelerator::hessian` directly.
The [second-order benchmark](../benchmarks/hvp.md) measures one and four
workers on the same plan.

## Sparse Jacobians at one point

Use `ParallelSparseJacobian` when a [sparse Jacobian](sparse.md) has
enough reverse sweeps to keep several cores busy at a single input point.
Link `AdjointForge::Acceleration`. The caller computes all forward values
once. Workers read these values and run separate groups of reverse sweeps,
each writing its own CSR rows directly into the result. Workers can take
additional chunks of sweeps as they finish. The caller owns sweep zero
and reuses its prepared buffers for any later chunks.

```cpp
#include <adjointforge/parallel.hpp>
#include <vector>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input(), y = r.input();
    const auto f = r.finalize({x*x, y*y, x*y, x+y});
    const af::SparseJacobian plan(f);
    af::ParallelSparseJacobian pool(plan, 2);
    std::vector<double> inputs{2, 3}, values(f.outputCount()), entries(plan.nonzeros());
    pool.evaluate(inputs, values, entries);
    return entries == std::vector<double>{4, 6, 3, 2, 1, 1} ? 0 : 1;
}
```

The required worker count includes the caller. The optional third
argument, `minimumSweepsPerWorker`, defaults to 1. Both must be positive.
The pool uses at most `plan.sweeps() / minimumSweepsPerWorker` streams,
falling back to the caller when fewer than two can participate. Increase
the minimum if the cost of waking workers dominates. For a diagonal
Jacobian just use the header-only plan, since it needs only one sweep.

The pool retains the plan. Successful replays reuse the prepared buffers.
For the ordinary pool, `pool.workspaceBytes()` covers one shared array of forward values and an
adjoint array for each configured worker, including idle workers. Each
array stores `f.nodeCount()` doubles. Budget separately for caller buffers,
the plan, thread stacks and synchronization. A moved-from pool reports
zero workers and bytes and throws `std::logic_error` on evaluation.

Supply three distinct vectors sized to the input count, output count and
`plan.nonzeros()`. A size or alias error leaves destinations unchanged.
If evaluation fails numerically, the pool waits for all writes to stop and
fills both destinations with NaNs. After a reverse error the caller checks
outputs in declaration order to find the first failure, just as in serial
replay. Reuse the pool for the next point.

For a long graph, pass a checkpoint plan for the same function as the
second argument. The worker count and optional minimum follow it.

```cpp
const af::CheckpointPlan blocks(f);
af::ParallelSparseJacobian compact(plan, blocks, 4);
compact.evaluate(inputs, values, entries);
```

All workers read one set of saved boundaries. The caller uses the
checkpoint workspace for its own sweeps. With S live slots and B nodes
per block, each additional worker needs S doubles for adjoints and B
for local recomputation. In the single-block case all workers read the
same forward block, so each extra worker needs just S doubles.
`compact.workspaceBytes()` includes the shared boundaries and all worker
scratch. Add `blocks.mappingBytes()` once for the shared map. Custom
functions may be invoked on several workers during reconstruction.

See the [issuer curve benchmark](../benchmarks/parallel_sparse.md) for a
comparison of serial evaluation and one, two and four workers.

## Ownership and failures

All pools evaluate synchronously. Keep buffers alive and free of external writes
for the whole call. Calls on the same pool are serialized. Independent
pools can run concurrently and share the same prepared plan. The pool is
movable. Finish all requests before moving or destroying it. Destruction
joins all background threads. Prepare and run the pool in the default
floating-point environment described in the acceleration guide.

Validation precedes dispatch. If several batch partitions encounter
numerical errors or callback exceptions, the evaluator waits for workers to finish, preserves
all rows before the first failing row, fills that row and the rest of the
batch with NaNs and rethrows the exception from the earliest failed row.
The next batch can reuse the pool. If creating a background thread fails,
already started threads are joined before construction propagates the
exception.

## Concurrency tests

A build with acceleration and testing enabled includes a 16-round check
with four simultaneous callers. Set `ADJOINTFORGE_EXTENDED_TESTS=ON` to
add a 512-round run. The [stress test](../tests/concurrency_stress.cpp)
varies batch sizes and directions from fixed seeds, rotates the caller
that triggers a singular derivative, then checks the result of a successful
replay on the same pool. It also holds private workspaces while other
callers evict plans and clear the cache. Thread scheduling varies between
runs. Checks use exact analytic values and never depend on which thread
finishes first.

To reproduce the race checks on a Linux x86-64 host with Clang and its
ThreadSanitizer runtime, use a fresh build directory.

```sh
CXX=clang++ CXXFLAGS="-O1 -fsanitize=thread -fno-omit-frame-pointer" \
  cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug \
    -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON \
    -DADJOINTFORGE_REQUIRE_JIT_TEST=ON -DADJOINTFORGE_EXTENDED_TESTS=ON
cmake --build build-tsan --parallel 2 --target adjointforge_concurrency_tests
TSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-tsan -L concurrency --output-on-failure --no-tests=error
```

ThreadSanitizer instruments the C++ library and callers. The machine code
emitted at runtime runs without compiler instrumentation. The numerical
checks also run on Windows x86, Windows x64 and Linux x64 in Release mode.
To repeat just the long test, add `-L stress --repeat until-fail:10` in
place of `-L concurrency`. Use a separate build for AddressSanitizer.
