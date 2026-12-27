# Portfolio sensitivity benchmark

Build from the repository root with a C++17 compiler.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_portfolio_benchmark
./build-bench/adjointforge_portfolio_benchmark
```

With Visual Studio, add `-A x64` or `-A Win32` when configuring a fresh directory.
Run `.\build-bench\Release\adjointforge_portfolio_benchmark.exe` in PowerShell.
Use `--smoke` to validate one sample of 1,027 scenarios.

## Model and checks

Twelve bonds mature every two years from year 2 to year 24. Each pays a
fixed annual coupon and repays 100 at maturity. They share 24 continuously
compounded annual zero rates and the same accumulated discounted coupon
stream. Each scenario supplies one curve and twelve signed positions, held
fixed when differentiating. Positions vary by scenario.

For prices `P`, rates `r` and positions `w`, the portfolio gradient is the
vector–Jacobian product (VJP) `wᵀ (∂P/∂r)`. The runner checks all twelve
prices and all 24 portfolio derivatives against an independent cash-flow
calculation before timing each path. A payment with discounted value `pv`
in year `t` adds `-w * t * pv` to that year's sensitivity. The absolute
error tolerance is `1e-10 * (1 + abs(reference))`.

## Reading results

- **Separate** computes each bond's gradient and adds its weighted
  contribution. Scalar replay shares one forward pass across twelve reverse
  passes. The accelerator and four-worker pool use twelve separate batch
  calls, each including its own forward pass. Their timings include serial
  aggregation of the returned gradients.
- **VJP** computes all prices and one portfolio gradient in one forward and
  one weighted reverse pass per scenario. The seed vector stores the twelve
  positions for each row in bond order.
- **Speedup** divides separate time by VJP time for the same runner. The
  accelerator comparison also reflects avoided forward passes, data movement
  and dispatch overhead. The `x4` suffix counts the caller among four workers.

Each timing is the median of five wall-clock measurements of 4,099 scenarios,
divided by the row count. The runner reuses prepared workspaces and preallocated
buffers. Setup, compilation, worker creation and validation happen outside
the timed calls. It reports the automatically chosen backend and skips the JIT
row when no native code was generated.
