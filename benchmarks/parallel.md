# Parallel batch benchmark

Build from the repository root with a C++17 compiler.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_parallel_benchmark
./build-bench/adjointforge_parallel_benchmark
```

With Visual Studio, add `-A x64` or `-A Win32` when configuring a new build
directory and run `.\build-bench\Release\adjointforge_parallel_benchmark.exe`.
Use `--smoke` for a quick correctness check with one batch each of 67 and 1,027
rows. Use the default mode for performance measurements.

## Workload

A 20-year bond pays a fixed annual coupon and repays 100 at maturity.
Each row supplies a coupon amount and 20 one-year forward rates. Scenarios
vary the coupon, rate level and curve slope. The model discounts each
payment by accumulating one-year discount factors. Both timings produce the
full price and the present value of principal. The second timing also returns
all 21 first derivatives of the full price.

The benchmark uses the automatically selected backend and reports interpreted
and JIT execution separately. JIT is skipped when no native code was generated.
Before timing each runner, the program compares both prices and every
derivative of each output against scalar batch replay, allowing an absolute
error of `1e-11 * (1 + abs(reference))`.

## Reading results

- **Serial** runs one prepared accelerator workspace on the calling thread.
  The **default 4** row uses a four-worker pool with the standard minimum
  of 256 rows per worker. On the short batch it runs on the caller alone.
  The **workers** rows request 1, 2, 4 or 8 workers including the caller,
  lowering the minimum to one row to expose dispatch overhead. The one-worker
  row measures wrapper overhead.
- **Timing** reports median nanoseconds per scenario across five samples.
  Each sample divides elapsed wall time by all scenarios evaluated, using
  32 batches of 67 rows or one batch of 16,387 rows. Timing includes worker
  dispatch, synchronization, buffer writes and checksum sampling. Recording,
  compilation, thread creation and validation happen outside the timed loops.
- **Speedup** divides the matching serial median by the worker median.
  Values below 1 indicate a slowdown. Compare within the same batch size,
  execution mode and output request. Short batches may spend more time
  coordinating workers than calculating prices.

Repeat on an idle host. Record the CPU, core or container quota, OS, compiler
flags and revision. Eight workers can oversubscribe small machines.
