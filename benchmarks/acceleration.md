# Batch acceleration benchmark

Build the optional acceleration library and benchmark together from the
repository root. Each SIMD implementation runs only when it is available in
this build and supported by the host CPU and operating system.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_acceleration_benchmark
./build-bench/adjointforge_acceleration_benchmark 100
```

For Visual Studio, add `-A x64` or `-A Win32` when configuring a fresh directory.
Run `.\build-bench\Release\adjointforge_acceleration_benchmark.exe 100` in
PowerShell. The optional argument sets the positive number of batches per
timing. It defaults to 100. Use 1 for a short validation run.

## Optional 30-year yield curve

Pass `--curve` before the batch count to run only the longer model. It defaults
to 10 batches per timing. The original three benchmarks stay unchanged.

```sh
./build-bench/adjointforge_acceleration_benchmark --curve 10
```

The model discounts 120 quarterly payments on principal of 100 at a 4.5%
annual coupon and returns principal at maturity. It linearly interpolates 31
continuously compounded zero rates at annual maturities from year 0 to year
30. The short-end rate anchors interpolation before the first anniversary.
Synthetic scenarios shift the curve by up to 300 basis points and tilt the
short and long ends in opposite directions by up to 100 basis points.

The runner checks each price and all 31 sensitivities against an independent
double calculation. Each payment contributes `-time * discounted payment`
to the derivative with respect to its interpolated rate, split between the
two adjacent buckets using their interpolation weights. Sensitivities are
per unit of decimal rate. Multiply a derivative by 0.0001 for the approximate
price change from a one-basis-point bump to its bucket.

Compare the original and [optimized](../docs/optimization.md) graphs on the
same inputs. The runner reports graph optimization time separately from
backend setup. Both snapshots reuse curve inputs across payments. Unlike
the flat-rate bond, each quarter requires interpolation or a fresh rate
lookup and a separate exponential.

## What is measured

The benchmark compares scalar `evaluateBatch` with interpreted and JIT
execution for each available SIMD backend (SSE2, AVX2 and AVX-512).
Each mode uses the same iteration count and the same 1,027 deterministic
scenarios per batch, including a final partial vector. Execution is
single-threaded. The models exercise different parts of the evaluator.

- **Polynomial** starts with `p = x` and `q = y`, updates `p = x * p + y` and
  `q = y * q + x` 24 times, then returns `p * q`. The reverse pass computes
  both input derivatives.
- **Coupon bond** discounts 20 annual coupon payments and a final principal
  of 100 using a flat annual effective rate. The reverse pass differentiates
  the price with respect to the coupon amount and the rate.
- **Black–Scholes** prices the [same call and put](../examples/option_model.hpp)
  across varying spots, volatilities, rates and times to maturity. The
  reverse pass computes all five derivatives of the call, including strike.

| Column | Units and scope |
| --- | --- |
| Full B | Numeric workspace bytes for values and derivatives. Scalar tails reuse these buffers. |
| Price B | Numeric workspace bytes for the value-only timing. |
| Code bytes | Native instructions reported by `codeBytes()`. Interpreted runs report zero. This excludes the graph and workspace. |
| Setup | Microseconds for one full workspace creation plus accelerator construction and any code generation. Recording, input generation and output allocation are excluded. |
| Forward | Mean nanoseconds per scenario to read the inputs and write all prices or polynomial values. |
| Forward+reverse | Mean nanoseconds per scenario to compute all values and write the full gradient of the first output. |
| Checksum | A sample of values and derivatives accumulated during both timings to keep results observable. |

The runner marks unavailable backends as skipped. If a JIT request falls back
to interpretation, it prints `no native code generated` and omits the duplicate
timing. A JIT result can include interpreted operations between compiled regions.

Before each pair of timings the runner checks all values in both modes and
all requested derivatives against scalar replay. It requires absolute error
at most `1e-11 * (1 + abs(reference))`. The timing loops reuse workspaces and
preallocated vectors. They include batch validation, data movement and
checksum sampling. Setup is a single observation and may be noisy.

For comparisons, repeat on an idle host and report the commit, CPU, OS,
architecture, compiler and flags. Compare the same model and column across
backends. To assess JIT costs, compare with the interpreted result at the same
width. If JIT saves time per scenario, divide its additional setup time
in nanoseconds by the nanoseconds saved per scenario to estimate the number
of scenarios needed to recover that cost. A wider vector may cost more on
models dominated by scalar math functions or on CPUs that reduce frequency
under wide vector instructions.
