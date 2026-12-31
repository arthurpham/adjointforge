# Performance benchmarks

## Financial workloads

The [finance suite](finance/README.md) measures two-curve bootstrapping,
swaption surface calibration, Monte Carlo CVA, Bermudan swaptions and
a 4,096-trade portfolio. Use the `adjointforge_measure_finance` target
with the same build options as below to collect timings and memory
measurements in separate processes.

## Run the acceleration suite

The `adjointforge_measure` target builds and runs the [fused polynomial](fused.md),
[log-return options](vector_math.md), [SIMD exponential](vector_exp.md), tuning, bond strip,
Hessian-vector product, dense Hessian, [sparse Jacobian](sparse.md),
[parallel issuer curves](parallel_sparse.md), [graph preparation](preparation.md),
[compact replay](compact.md), [packed reverse](packed_reverse.md),
[discounted exposure](packed_reverse.md#discounted-exposure), [worker dispatch](workers.md),
[loop reduction](reduction.md), [compact aggregation](aggregation.md),
[repeated payment blocks](../docs/repeated.md),
[custom options](custom.md), plan cache,
[JIT construction](jit_compile.md) and [financial workloads](finance/README.md)
in sequence. Each executable verifies results against its own
reference before reporting success. Timings are informational. Use a
quiet deployment host to compare backends and repeat runs to estimate
variation.

The suite also launches eleven fresh [peak memory](peak.md) processes.
Each measures a single operation and pool size so that high-water marks
stay independent. Run those commands individually to repeat a measurement.

```sh
cmake -S . -B build-perf -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON
cmake --build build-perf --config Release --target adjointforge_measure
```

With Visual Studio, add `-A Win32` or `-A x64` to the configure command.
Use separate build directories for each target. To measure only interpreted
backends, configure with `-DADJOINTFORGE_ENABLE_JIT=OFF`.

The separate [burst benchmark](workers.md#requests-after-an-idle-gap) measures
the first request after a pause and the next seven. Run it individually
to see median, 95th and 99th percentile latency on the target system.

The [regression tracker](tracking.md) records medians and speedups for
log-return options, sparse issuer curves, compact projections and custom
option rules. It also tracks graph preparation, archive sizes, cold cache
requests, the cost of sharing JIT plans, generated code sizes and workspace
bytes. Each measured CI run saves
the raw benchmark log and a JSON report for each target platform.

## Discounted cash flow benchmark

From the repository root, configure an optimized build with the optional
benchmark enabled. It requires only a C++17 compiler and the standard library.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_benchmark
./build-bench/adjointforge_benchmark 10000
```

With Visual Studio, add `-A x64` or `-A Win32` when configuring a fresh build
directory. Run `.\build-bench\Release\adjointforge_benchmark.exe 10000` in
PowerShell. The optional argument sets iterations per case and defaults to 10,000.

The model discounts 32 quarterly unit payments plus a final principal of 100.
Each payment has an independent continuously compounded rate. Before timing,
the program checks prices against native `double` evaluations and all 32
partials against central differences on 128 deterministic curves.

| Case | Work per iteration |
| --- | --- |
| Record + finalize | Record the model, finalize the function and destroy both. |
| Native price | Evaluate the same formula with doubles. |
| Prepared forward | Load a curve, run forward and read the value. |
| Prepared forward + reverse | Run the previous case, run reverse and read all partials. |
| Native price + differences | Price once and reprice twice per rate with a bump of 0.00001. |

Both replay cases reuse one workspace. Each line reports mean wall-clock
nanoseconds per iteration and a checksum to keep results observable. The
gradient checksums can differ slightly due to finite-difference error.

Use the same iteration count and repeat runs on an idle machine. Report
the commit, CPU, OS, target architecture, compiler version and optimization
flags. Timing includes loop and checksum overhead and depends on math libraries,
CPU frequency and system load. This single-threaded workload measures one
model and makes no prediction about other portfolios or parallel throughput.

See also the [parallel worker benchmark](parallel.md) for batch scaling.
The [portfolio benchmark](portfolio.md) compares separate gradients with a single weighted reverse sweep.

## Monte Carlo pricing

The [loop reduction benchmark](reduction.md) compares a bounded loop over
batches with one and four workers summing values and shared-input gradients
inside the accelerator. The [compact aggregation benchmark](aggregation.md)
checks 553 exposure statistics and 36 sensitivities against a direct calculation.

The [Asian option benchmark](monte_carlo.md) streams simulated paths through
a single model using scalar, SIMD and JIT execution with one or four workers.
It checks each price and all 15 derivatives against an independent calculation.
Use `--paths 1000000` for a million paths with fixed working storage.

## Second-order curve risk

The [curve risk benchmark](second_order.md) compares one Hessian-vector
product with a dense 30-by-30 Hessian for a bond portfolio. It needs only
the header-only core.

## Volatility swaps

The [six-leg volatility swap benchmark](transforms.md) exercises the
compiled reverse sweep for `log1p` and square roots. It reports separate
price and price-with-gradient timings for each supported vector width.

## Wide input and output buffers

The [wide portfolio benchmark](tiles.md) reports throughput for a model
with 128 inputs, 129 outputs and repeated report columns. It measures
the cost of reading and writing caller buffers alongside the arithmetic.

## Batched second derivatives

The [HVP benchmark](hvp.md) validates and times values, gradients and
Hessian-vector products for tracking variance, a 12-year coupon bond and realized volatility.

## Dense second derivatives

The [basket option benchmark](dense.md) computes all 1,089 second spot
derivatives and compares scalar, SIMD and native execution.

## Large forward models

The [projection benchmark](compact.md) compares ordinary replay with
compact values, directional derivatives, checkpointed gradients and
Hessian-vector products for a 30-year daily insurance model. It reports per-worker scratch, shared mapping
storage, setup cost and replay time.

See the [plan cache benchmark](cache.md) to compare preparation cost
and cache hits for both first- and second-order plans.

The [tuning benchmark](tuning.md) measures six operations on one bond
and verifies the selected plans on a second set of curves.

The [bond strip benchmark](jvp.md) measures batched directional derivatives
for 63 output prices and rates across the available SIMD and JIT modes.
