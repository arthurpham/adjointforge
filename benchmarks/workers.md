# Worker dispatch benchmark

The [worker benchmark](workers.cpp) compares one and four configured workers,
including the caller, on four requests. It uses the public C++17
[parallel](../docs/parallel.md) and [reduction](../docs/reduction.md) APIs.

| Case | Method | Rows | Calls per sample |
| --- | --- | ---: | ---: |
| Partial | Scalar quadratic prices, minimum 32 rows per worker. Two workers can participate. | 64 | 4,096 |
| Full | Same pool, enough work for four participants | 128 | 4,096 |
| Skew | Scalar callback doing 512 additions for each row in the first quarter and returning its input elsewhere | 8,192 | 16 |
| Groups | Four adjacent groups, each summing a scaled price and its derivative with respect to the shared scale | 262,144 | 16 |

The scalar cases isolate dispatch from CPU feature selection. Groups
uses the automatic backend and requests native code. Compare the same
backend and actual compilation mode across runs.

```sh
cmake -S . -B perf -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON
cmake --build perf --config Release --target adjointforge_workers_benchmark
./perf/adjointforge_workers_benchmark
```

For Visual Studio, add `-A Win32` or `-A x64` in separate build directories
and run `.\perf\Release\adjointforge_workers_benchmark.exe`. Use `--smoke`
for a short correctness check.

Each entry shows median wall time per call over seven samples after
warm-up. Each sample times a sequence of back-to-back calls, alternating
which pool goes first. Checks against exact formulas run after each
sequence. Construction and validation of returned results are outside
the timed interval. Short back-to-back calls include bounded polling.
An application with long gaps between calls can see higher wake-up
latencies. Report the available cores and competing load when comparing
results. No latency threshold governs test success.
