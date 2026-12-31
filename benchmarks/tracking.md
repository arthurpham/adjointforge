# Tracking benchmark regressions

Use `tools/benchmark_report.py` with Python 3.9 or later. It reads a full
[`adjointforge_measure` run](README.md#run-the-acceleration-suite) and tracks
the following workloads with independent checks.

| Workload | Median | Speedup reference |
| --- | --- | --- |
| [Financial workloads](finance/README.md) | Milliseconds per complete case, from a single surface fit to 65,536 CVA paths | Central differences for the same risk report. Price alone has no speedup reference |
| [Log-return options](vector_math.md) | Nanoseconds per scenario for price or price plus gradient | Scalar replay of the same operation |
| [Issuer curves](parallel_sparse.md) | Microseconds per portfolio for prices and the sparse Jacobian | Serial sparse replay |
| [Insurance projection](compact.md) | Microseconds per scenario for values, JVP, gradient, HVP, Jacobian or Hessian | Ordinary replay of the same operation |
| [Worker dispatch](workers.md) | Microseconds per call for short batches, skewed costs and small group sums | One worker for the same case |
| [Packed reverse](packed_reverse.md) | Milliseconds and scratch for 4,096 balances and all input gradients | One worker on the same backend |
| [Discounted exposure](packed_reverse.md#discounted-exposure) | Milliseconds, code, maps and reduction scratch for 8,195 scenarios in five or eight groups | One worker with the same group count, backend and math mode |
| [Loop reduction](reduction.md) | Milliseconds and scratch for 32,768 scenarios | Tiled batches on the same backend |
| [Compact aggregation](aggregation.md) | Milliseconds, scratch and code for 16,384 scenarios | Manual compact aggregation on the same backend for the compact cases |
| [Repeated payment block](../docs/repeated.md) | Milliseconds for eight scenarios of 262,144 steps | Interpreted block on the same backend |
| [Custom calls](custom.md) | Microseconds per scenario for value, gradient and HVP | Expanded formula on the same backend |
| [JIT compilation](jit_compile.md) | Microseconds per fresh plan, by graph, sweep and SIMD width | Compare latency directly across builds |
| [Graph preparation](preparation.md) | Milliseconds per operation | Reserved direct recording for recording methods, new byte vector for saving |
| [Sparse projection](parallel_sparse.md#long-projection) | Microseconds per Jacobian and scratch for one or four workers | Ordinary sparse replay at the same worker count |
| [Sparse planning](preparation.md#sparse-planning) | Microseconds and peak additional bytes to prepare eight rows | Compare the same input layout across builds |
| [Recording transfer](preparation.md#recording-transfer) | Milliseconds and peak additional bytes by input order | Ordinary snapshot |
| [Parallel projection](compact.md) | Microseconds per scenario and total pool scratch | One worker for the same operation |
| [Call strip archives](custom.md) | Microseconds per save or load | Expanded graph |
| [Cold HVP cache](cache.md) | Microseconds for four requests | One caller for four keys. One-key requests have no timing reference |
| [Shared JIT plans](jit_compile.md#sharing-one-plan) | Microseconds for three operations together | Three independent plans |
| [Code budget](jit_compile.md#large-graph-fallback) | Microseconds to prepare each large SSE2 plan | Compare the same operation across builds |

The [peak memory benchmark](peak.md) adds up to 13 byte counts to this
report. The suite launches eight replay processes for values, reverse,
JVP and HVP with one and four workers. One more process measures a
single four-worker pool in three stages. Two processes measure cold
construction of one and four JIT plans. The reporter checks workspace
and map sizes for the selected backend before recording the peaks.

## Find CI measurements

Open the workflow run summary to see the timing table. CI looks for the
latest earlier successful push to `main` in the same workflow and uses the
baseline for the same target platform. If the prior JSON is unavailable,
including on the first run, CI reports the current medians and speedups
without a comparison. The default 20% slowdown threshold is advisory.

Each benchmark artifact contains the raw `benchmark.log` and the parsed
`benchmark.json`. GitHub Actions retains the artifacts for 30 days under
the names `benchmark-v2-Linux-x64`, `benchmark-v2-Windows-Win32` and
`benchmark-v2-Windows-x64`. Download and extract one to reuse its JSON as
a baseline or inspect results for workloads outside the timing table.

## Compare two revisions

First configure a Release build as in the [benchmark guide](README.md).
Capture the baseline on the reference revision. Run the report only if
the build and all benchmark executables succeeded.

```sh
cmake --build build-perf --config Release --target adjointforge_measure > base.log
python3 tools/benchmark_report.py --log base.log --platform Linux-x64 --revision "$(git rev-parse HEAD)" --output base.json
```

Rebuild on the candidate revision with the same compiler, build flags
and target. Keep the two JSON files separate.

```sh
cmake --build build-perf --config Release --target adjointforge_measure > candidate.log
python3 tools/benchmark_report.py --log candidate.log --platform Linux-x64 --revision "$(git rev-parse HEAD)" --output candidate.json --baseline base.json
```

On Windows use `python` and the target label `Windows-Win32` or `Windows-x64`,
even if the Python interpreter has a different bitness. Capture UTF-8 logs,
for example with `| Out-File -Encoding utf8 candidate.log` in PowerShell.
The platform label identifies the target supplied by the caller. For local
runs you can include a machine and compiler in that label. The script
requires an exact platform match. Revision labels default to `local`.

## Read the comparison

The measurement target prints its compiler and version, CMake configuration,
target width, logical CPU count and processor brand. These describe the
C++ executable and its host, even if the Python reporting script runs
elsewhere. On x86 the brand comes from the CPU's extended identification
leaves when available. Other hosts can report `unknown`. The count comes
from `std::thread::hardware_concurrency()`. It can include logical processors
outside a job's CPU quota. The target records no machine name or serial number.

When the environments differ, the report shows both and flags the difference.
Earlier logs can lack this information. Matching labels still leave variation
from frequency scaling, background load and virtualization. Recheck a change
with alternating runs on one quiet host. The comparison keeps all shared
timings and applies the same threshold in every case.

The script prints a Markdown table and appends it to `GITHUB_STEP_SUMMARY`
when set. Use `--no-summary` to skip the append while preparing a baseline.
Positive latency changes mean slower execution. A speedup of `2.0x` means
half the latency of that run's corresponding reference. A dash in the JIT
speedup column indicates that compilation has no interpreted reference.

Expand the byte table to check scratch per worker, total scratch per
pool, the shared slot map, generated code, archives and peak additional
heap during preparation. A zero for `preparation/saveinto_peak` means that
writing into existing storage needed no extra heap. A zero for
`jit_budget/SSE2/product_code` indicates fallback before evaluation.

Entries under `process/` are resident high-water marks for the entire
executable. For example, `process/AVX2/reverse/pool_4_peak` includes
four workspaces plus the graph, runtime and touched stack pages.
The `ramp/active_1_peak`, `active_2_peak` and `active_4_peak` readings
are cumulative within one process. A skipped compilation has no entry.
Platforms without process counters can return `unavailable` for every
reading. Extended reports for the three CI platforms require process
counters. Partial counter failures are rejected. The raw log retains the
individual process times, including startup for the activation test.
These timings use a different sample count and stay outside the
seven-sample latency comparison. Repeat on the same host to assess
variation, especially for concurrent compilation.

Each `finance/` case uses six sequential fresh processes. The serial
controls are `bumps` and either `price` or `analytic`. The other four
runs use standard or vector math with one or four workers. For example,
`finance/cva/AVX2/JIT/standard/pool_4_ms` covers the simulation, exposure
profile and CVA sensitivities. Its speedup is the same host's
`finance/cva/double/bumps_ms` divided by that median. To measure scaling
alone, divide the matching `pool_1_ms` by `pool_4_ms`. The backend and
compilation mode in the keys are the ones that ran. A scalar fallback
uses standard math even when `vectorMath` was requested.

The reporter checks all seven warm samples, the median, problem sizes,
validation counts, plan sizes and agreement of value and risk checksums
across methods. It stores each process peak and each reverse run's total
scratch, shared map and generated code bytes. A zero code size denotes
interpretation. The log retains setup, the first call, individual samples
and error measurements. Earlier schema 2 logs can be used as baselines
without the financial workloads.

The prefix benchmark can round to zero milliseconds, so only its peak
allocation is compared. Compare the same backend and operation. Byte changes
are signed integer differences. They do not trigger the latency threshold.
When a runner selects a different SIMD width, the packed call strip results
appear as separate added and dropped metrics.

The default threshold flags increases **above 20%** in individual median
latencies. Flags are advisory on shared runners. If all timings rise but
speedups stay stable, check runner load and CPU model before attributing
the change to code. Repeat the measurement on a quiet machine. For a local
gate, add `--threshold-percent 10 --strict` to the comparison command.
Strict mode requires a baseline and exits 1 after writing the report if any
matched median exceeds the threshold. Invalid input or an incompatible
baseline exits 2 in either mode.

## JSON format

The original schema 2 logs cover a subset of the current workloads. The current
preparation table declares seven samples and identifies a run with the
additional tables. The reporter still accepts earlier schema 2 logs and
compares matching metrics in their JSON. Use `--require-extended`, as CI
does, to require the measurement environment and all current tables. Explicit skip lines account for
unavailable backends or JIT plans. The repeated projection also reports
the requested mode and whether the transition actually compiled. When
JIT falls back, only the interpreted time enters the table.
The budget table requires the SSE2
JIT. Smoke runs, incomplete tables, mismatched checksums and nonfinite
measurements are rejected. Schema 1 baselines are incompatible.

- `environment` records `compiler`, `build`, `bits`, `logical_cpus` (zero if
  unknown) and `cpu`. When available, `comparison.baseline_environment`
  records the same fields for the previous run.
- `times` maps each metric ID to its median. For example,
  `vector_math/AVX2/JIT/vectorMath/price_gradient_ns` records the cost of
  price plus gradient and `parallel_sparse/pool_4/portfolio_us` records
  four-worker portfolio latency.
- `speedups` divides the corresponding reference latency by each median.
  Timings without a reference, such as individual JIT sweeps, have no
  speedup entry. The cache key includes the SIMD backend and JIT mode.
- `bytes` records scratch, shared map, native code, archive and peak heap
  sizes separately. It also includes process peaks when available.
  For example, `projection/hvp/checkpoint_scratch` is the per-worker cost
  of a checkpointed HVP. `jit/mixed/SSE2/hvp_code` is the size of the
  generated regions for the mixed compilation workload.
- `comparison.change_bytes` records the current size minus the baseline
  size. `comparison.dropped_bytes` lists unavailable prior entries.
- With `--baseline`, `comparison.change_percent` stores
  `100 * (current / previous - 1)` rounded to six decimal places.
  `comparison.regressions` lists the matching metrics above the threshold.
  `comparison.added` and `comparison.dropped` identify metrics available
  in only one run. They never count as timing regressions.

Run `python3 tests/test_benchmark_report.py -v` to exercise the parser
and comparison rules without building the C++ targets.
