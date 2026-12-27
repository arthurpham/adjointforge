# Volatility swap benchmark

This single-threaded workload exercises `log1p`, square roots and their reverse
derivatives in a portfolio of six volatility swaps. Build from the repository
root with a C++17 compiler.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_transform_benchmark
./build-bench/adjointforge_transform_benchmark
```

With Visual Studio, add `-A x64` or `-A Win32` when configuring a new directory.
Run `.\build-bench\Release\adjointforge_transform_benchmark.exe` in
PowerShell. Use `--smoke` for one sample of 131 scenarios.

## Payoff and independent checks

Each scenario supplies 21 daily simple returns per leg. The deterministic
sample uses MT19937 with seed 1731 and returns between −3% and +3%.
Annualized realized volatility is the uncentered root mean square of daily
log returns multiplied by the square root of 252. At settlement, each leg
contributes `weight * (realized volatility - 0.18)` to the portfolio payoff.

For a leg with nonzero realized volatility `v`, signed weight `w` and daily
simple return `x`, its contribution to the payoff derivative is
`w * (252 / 21) * log1p(x) / (v * (1 + x))`. The benchmark independently
computes the norm with repeated `std::hypot` and verifies the payoff and all
126 derivatives before timing. Each field must agree within
`1e-11 * (1 + abs(reference))`.

## Reading results

The default reports median wall-clock nanoseconds per scenario across seven
batches of 2,051 rows. Both columns include input and output traffic. The
second also writes every gradient. Recording, code generation, workspace
preparation, validation and checksum sampling happen outside the timed calls.

Compare interpreted and JIT rows at the same SIMD width. Code bytes report
the generated code size. Some operations can still run through library math
functions. Unavailable backends and JIT requests that did not generate code
are explicitly skipped.
