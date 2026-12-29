# Portfolio pricing and risk benchmarks

Measure five reproducible financial workloads on Linux x64 and Windows
x64 or Win32. The C++17 drivers use synthetic markets and require only
AdjointForge with its optional acceleration library. They add no installed
headers or dependencies. The models illustrate computation costs and
simplifying assumptions. Validate any actual trade conventions separately.

| Case | One full call | Results per call |
| --- | --- | --- |
| `curves` | Bootstrap two curves and price 32 contracts on each of 4,097 markets | 4,097 present values and 147,492 quote sensitivities |
| `calibration` | Fit six parameters to 567 swaption premiums | 567 fitted premiums and 3,402 final Jacobian entries |
| `cva` | Simulate 65,536 paths at 20 dates for five netted forwards | CVA, 20 discounted exposure means and 10 CVA sensitivities |
| `bermudan` | Refit and roll back a 20-step Hull–White tree on 513 markets | 513 swaption prices and 11,286 sensitivities |
| `portfolio` | Reprice 4,096 positions on each of 129 markets | 129 net values and 2,064 sensitivities |

## Build and run

```sh
cmake -S . -B build-finance -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON
cmake --build build-finance --config Release --target adjointforge_finance_benchmark
ctest --test-dir build-finance -C Release -R "^finance_" --output-on-failure
cmake --build build-finance --config Release --target adjointforge_measure_finance
```

For Visual Studio add `-A x64` or `-A Win32` when configuring and use a
separate build directory per architecture. The last target launches 30 fresh
processes in sequence. The full [acceleration suite](../README.md) runs
the same commands and [tracks the medians and byte counts](../tracking.md).
Both targets run the serial controls and the `jit` and
`vector` methods with one and four workers for each case.

Run an individual measurement as
`adjointforge_finance_benchmark CASE METHOD WORKERS [--smoke] [--audit]`.
Each invocation prints one JSON object. A failed check exits with a nonzero
status. The following examples run a full four-worker measurement, export
all numbers from a single fit, and check a small case on Windows.

```sh
./build-finance/adjointforge_finance_benchmark curves jit 4
./build-finance/adjointforge_finance_benchmark calibration analytic 1 --audit > fit.json
```

```powershell
.\build-finance\Release\adjointforge_finance_benchmark.exe cva vector 4 --smoke
```

| Method | Calculation |
| --- | --- |
| `price` | Serial double-precision pricing or exposure means only. Available for every case except calibration. |
| `analytic` | Serial calibration with a hand-derived Bachelier Jacobian. |
| `bumps` | Serial pricing and risk by two-sided differences. Calibration uses this Jacobian throughout the fit. |
| `scalar` | Scalar interpreted reverse mode. |
| `simd` | Automatically selected interpreted backend. |
| `jit` | Request native code with standard math. |
| `vector` | Request native code with opt-in vector math. |

The four reverse methods accept 1, 2 or 4 workers, including the calling
thread. Inspect `backend`, `width` and `compiled` for the actual execution
path. An unavailable backend can fall back to scalar execution. Native
compilation can fall back to interpretation. Scalar operations use standard
math. Configuring with `ADJOINTFORGE_REQUIRE_JIT_TEST=ON` requires both
native methods to compile. The curve model uses arithmetic and square
roots, so enabling vector transcendental functions has no direct benefit.

## Repeat on a deployment host

The optional [sweep runner](../../tools/finance_sweep.py) uses the Python
3.9+ standard library. Run it on a quiet machine with the Release executable.
This example runs all five workloads ten times in separate processes.

```sh
python3 tools/finance_sweep.py ./build-finance/adjointforge_finance_benchmark --rounds 10 --output measurements
```

```powershell
python tools/finance_sweep.py .\build-finance\Release\adjointforge_finance_benchmark.exe --rounds 10 --output measurements
```

Each round runs both serial controls plus `scalar`, `simd`, `jit` and
`vector` with 1, 2 and 4 workers. That makes 14 configurations per case.
The runner shuffles each pair of rounds with a reproducible seed (default
1729), then reverses the order in the second round. The default is six
rounds. An odd count leaves the final round unpaired. Use `--cases curves
bermudan` to select workloads or `--smoke --rounds 1` to test the setup.

Choose an output directory without previous sweep files. `run.json` records
the executable digest, operating system, available CPU affinity and options.
`raw.jsonl` stores each measured process with its round and position.
`summary.csv` gives equal weight to each process and reports the median and
inclusive quartiles of the per-process warm medians. `cold_ms` is the median
of paired setup and first-call sums. `peak_bytes` and `max_peak_bytes` are
the median and maximum measured process peaks across runs. Unavailable peaks
are blank.

`vs_bumps` divides the median time for the matching serial risk calculation by
the current median. `vs_one_worker` uses the same method at one worker as
its reference. The runner checks for missing rounds, changing plans and
numerical disagreement. See [CI tracking](../tracking.md) for historical
comparisons using the smaller 30-process suite.

## Read the measurements

* `setup_ms` includes preparing the market buffers, recording and finalizing
  the graph, preparing the backend, allocating scratch and starting the pool
  when applicable. Fixed trade definitions precede setup. `first_ms` measures
  the first complete call. Use their sum for the measured cost through first
  result. Neither includes starting the executable.
* `samples_ms` contains seven further calls. `median_ms` is their median
  in milliseconds for **the entire workload** in the table. The timing
  includes the fit, or generating random numbers and reducing simulated
  results, where applicable. Output poisoning, checksums, reference checks
  and JSON formatting are outside the timed interval. Each fit starts from
  zero and each simulation starts from the same first path.
* `peak_bytes` is the process high-water mark through measurement, read
  before running the reference checks. It is Linux `VmHWM` or the Windows
  peak working set. Zero indicates an unavailable reading. `workspace_bytes`
  covers the library's numeric workspace across workers. `map_bytes` and
  `code_bytes` describe shared index storage and generated instructions.
  The three counters cannot be added to the process peak. Double controls
  have no library workspace.
* `--smoke` uses smaller workloads, including 35 rows for the three scenario
  cases, 87 positions, 45 calibration points and 1,024 paths. `--audit`
  keeps the requested problem size, checks every risk entry and exports
  `market`, `values`, `risks` and case-specific `extra` arrays. Either flag
  reduces the warm sample count to one. Use the default mode for timing.
* Every repetition must return finite and repeatable weighted checksums.
  Every value is checked against a double reference. Ordinary scenario runs
  check all risk buckets on the first two, middle and last rows. Both flags
  extend the checks to all rows. Calibration and CVA always check all
  sensitivities. The report includes check counts and maximum absolute errors.
  A finite-difference run uses a second bump size for scenario validation.

Compare `jit` or `vector` with `bumps` for the cost of computing the same
risk report. `price` is a lower-work control. `analytic` is also a complete
fit and may be faster for this particular surface. Compare pool sizes
within the same method on the same host. Repeat fresh-process runs on a
quiet target machine before selecting an execution mode.

## Models and audit arrays

All rates, volatilities and recovery fractions use decimal units. Risk
entries are raw derivatives per unit change. Multiply a rate sensitivity by
0.0001 for the first-order effect of a one-basis-point move. Scenario
arrays are row-major in the market order below, with one net value per row.
The second market includes a negative-rate stress.

### [Two-curve bootstrap](curves.hpp)

The first 12 inputs are annual par overnight-indexed swap rates. Solve
successive annual discount factors and use log-linear interpolation for
the intervening half years. The next 24 inputs are semiannual par term
swap rates in maturity order. Differences in discounted fixed legs give
the additional floating coupons and hence projection factors. Repricing
checks both sets of par quotes.

The portfolio holds 24 staggered payer swaps ending at year 12 and eight
18-month compounded forward contracts. The latter use a ratio of projection
factors. All accrual periods are regular. Risk includes the bootstrap.
Central bumps use `1e-6` per quote.

### [Normal swaption surface](calibration.hpp)

A 9 × 7 × 9 expiry, tenor and strike grid is priced with a Bachelier payer
formula. Normal volatility is 0.008 times the exponential of a linear
combination of `1, x, y, x*y, z, z*z`. Here `x` and `y` are normalized
expiry and tenor, and `z` is moneyness scaled by the square root of expiry.
This is a numerical fit to synthetic data with known coefficients.

Each call runs six damped Gauss–Newton updates and a final repricing.
Reverse mode differentiates each quote independently and passes the first
six partials to the same Cholesky solver as the controls. The solver checks
the recovered coefficients, premium residuals and analytic Jacobian.
Each `market` row contains expiry, tenor, forward, strike, annuity and target.
`extra` contains the six fitted coefficients. `risks` gives the six premium
derivatives per quote at the solution. These are local Jacobian entries.
The benchmark does not differentiate the optimizer. Bumps use `1e-5`.

### [Monte Carlo credit valuation adjustment](cva.hpp)

Five equity forwards settle at consecutive years. At each quarter through
year five, value the remaining net position immediately before settlement.
Use a lognormal risk-neutral stock process, deterministic annual hazard
buckets and independence between default and exposure. Unilateral CVA is
the sum of mean discounted positive exposures times incremental default
probabilities and loss given default.

Rows form antithetic pairs from counter-based Box–Muller draws. All runs
use the same 32 equal groups. `LoopReducer` generates tiles on demand and
sums the CVA gradient only for the ten shared inputs. `market` holds spot,
volatility, interest rate, dividend yield, recovery and five annual
hazards. `values` gives CVA followed by the 20 discounted exposure means.
`extra` contains the same 21 means per group in group order. Pathwise
derivatives use zero at the positive-part kink. Bumps share the same draws
and use `1e-6` for spot, `1e-8` for the rate and dividend yield, and `1e-7`
elsewhere. Outside the timer, the central-difference driver checks every
path and date for a change in the sign of exposure between the two shifts.

An independent discounted cash-flow calculation checks the same paths and
their derivatives. A separate Black expectation check allows eight standard
errors estimated from the group means, keeping pairs together. This sampling
check is distinct from the numerical errors reported in the JSON.

### [Bermudan payer swaption](bermudan.hpp)

The 20 continuously compounded half-year zero rates are followed by mean
reversion and short-rate volatility. Calibrate a recombining trinomial
Hull–White tree to each discount factor. Roll back the fixed bond and
option, comparing continued holding with exercise into a 2.6% payer swap
at years 1 through 9. Both legs pay semiannually through year 10.
At an exact exercise tie the derivative follows continuation.

Checks include state-price sums, transition validity and bounds from last-
date and semiannual exercise. Bumps use `1e-8` to reduce the chance of
changing exercise branches. The fixed grid is part of the workload.

### [Mixed portfolio](portfolio.hpp)

The book contains signed annual coupon bonds, swaps, normal caplets, FX
forwards and European equity calls and puts. Discount factors are shared
across trades. The benchmark records the entire net portfolio as a single
graph. `market` holds ten annual zero rates, a foreign interest rate, FX
spot, stock price, dividend yield, equity volatility and normal caplet
volatility. The FX spot sensitivity also has a cash-flow check. Bumps use
`1e-3` for the stock price and `1e-6` elsewhere.
