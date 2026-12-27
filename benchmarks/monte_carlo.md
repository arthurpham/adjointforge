# Streaming Monte Carlo benchmark

This example estimates the price, delta, vega and rho of a one-year
arithmetic Asian call on a non-dividend-paying stock. Spot and strike are
100, annual volatility is 20% and the continuously compounded annual rate is
3%. The option averages 12 monthly closing prices, excluding today's spot.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_monte_carlo_benchmark
./build-bench/adjointforge_monte_carlo_benchmark --paths 1000000
```

With Visual Studio, add `-A x64` or `-A Win32` when configuring a fresh directory
and run `.\build-bench\Release\adjointforge_monte_carlo_benchmark.exe`.
The default is 250,000 paths. Use `--paths N` with at least two paths, or
`--smoke` for one complete chunk and a 17-path remainder.

## Simulation and validation

Every runner starts the same `std::mt19937` stream with seed 73421. An explicit
Box–Muller transform converts successive pairs of draws into independent
standard normal shocks. Random numbers are generated before dispatch. The
thread count does not affect the draw order or the order of summation. The
last few bits of transcendental functions can vary across platforms.

The recorded graph advances geometric Brownian motion one month at a time.
An independent calculation checks every path directly at each fixing date,
with Brownian level `W(t)` equal to the sum of shocks through that date
multiplied by the square root of the monthly time step.

```text
S(t) = spot * exp((r - volatility² / 2) * t + volatility * W(t))
A    = mean(S(t))
D    = exp(-r * T)
```

For `A > strike`, the pathwise estimates hold the shocks fixed.

| Quantity | Contribution |
| --- | --- |
| Price | `D * (A - strike)` |
| Delta | `D * A / spot` |
| Vega | `D * mean(S(t) * (W(t) - volatility * t))` |
| Rho | `D * (mean(t * S(t)) - T * (A - strike))` |

At or below strike, all contributions are zero. Vega and rho use unit changes
in decimal volatility and rate. Multiply vega by 0.01 for a volatility point
and rho by 0.0001 for a basis point. The benchmark also checks all 12 shock
derivatives from the sum of stock levels at and after each shock. The error
tolerance per field is `1e-10 * (1 + abs(reference))`.

## Reading results

The means and their Monte Carlo standard errors use online updates in
path order. Standard errors are the sample standard deviations divided by
the square root of the path count. They describe sampling uncertainty shared
by all runners using the same paths.

The three row buffers hold at most 4,096 paths, or 992 KiB of doubles in
total. Their size is independent of the requested path count. Each worker
also has its own evaluation workspace. The `x4` rows request four workers,
including the caller. A small remainder may use fewer workers.

The reported nanoseconds per path divide total wall time inside the batch
calls by the number of paths. These calls include prices, gradients and
worker coordination. They exclude graph recording, compilation, worker
creation, random draws, validation and the final reduction. Repeat on an
idle machine for timing comparisons. A JIT row is skipped if the chosen
backend generated no native code.
