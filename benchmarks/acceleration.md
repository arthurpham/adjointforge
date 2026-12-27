# Batch acceleration benchmark

Build the optional acceleration library and benchmark together from the
repository root. Each SIMD implementation runs only when it is available in
this build and supported by the host CPU and operating system.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_acceleration_benchmark
./build-bench/adjointforge_acceleration_benchmark 100
```

For Visual Studio, add `-A x64` or `-A Win32` when configuring a fresh directory.
Run `.\build-bench\Release\adjointforge_acceleration_benchmark.exe 100` in
PowerShell. The optional argument sets the positive number of batches per
timing. It defaults to 100. Use 1 for a short validation run.

## What is measured

The benchmark compares scalar `evaluateBatch` with available SSE2, AVX2 and
AVX-512 backends. Each single-threaded batch contains 1,027 deterministic
scenarios, including a final partial vector. The models exercise different
parts of the evaluator.

- **Polynomial** starts with `p = x` and `q = y`, updates `p = x * p + y` and
  `q = y * q + x` 24 times, then returns `p * q`. The reverse pass computes
  both input derivatives.
- **Black–Scholes** prices the [same call and put](../examples/option_model.hpp)
  across varying spots, volatilities, rates and times to maturity. The
  reverse pass computes all five derivatives of the call, including strike.

| Column | Units and scope |
| --- | --- |
| Setup | Microseconds for one workspace creation plus accelerator construction where applicable. Recording, input generation and output allocation are excluded. |
| Forward | Mean nanoseconds per scenario to read the inputs and write all prices or polynomial values. |
| Forward+reverse | Mean nanoseconds per scenario to compute all values and write the full gradient of the first output. |
| Checksum | A sample of values and derivatives accumulated during both timings to keep results observable. |

Before each pair of timings the runner checks all values in both modes and
all requested derivatives against scalar replay. It requires absolute error
at most `1e-11 * (1 + abs(reference))`. The timing loops reuse workspaces and
preallocated vectors. They include batch validation, data movement and
checksum sampling. Setup is a single observation and may be noisy.

For comparisons, repeat on an idle host and report the commit, CPU, OS,
architecture, compiler and flags. Compare the same model and column across
backends. A wider vector may cost more on models dominated by scalar math
functions or on CPUs that reduce frequency under wide vector instructions.
