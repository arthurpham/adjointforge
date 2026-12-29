# Tracking benchmark regressions

Use `tools/benchmark_report.py` with Python 3.9 or later. It reads a full
[`adjointforge_measure` run](README.md#run-the-acceleration-suite) and tracks
five workloads with independent reference checks.

| Workload | Median | Speedup reference |
| --- | --- | --- |
| [Log-return options](vector_math.md) | Nanoseconds per scenario for price or price plus gradient | Scalar replay of the same operation |
| [Issuer curves](parallel_sparse.md) | Microseconds per portfolio for prices and the sparse Jacobian | Serial sparse replay |
| [Insurance projection](compact.md) | Microseconds per scenario for values, JVP, gradient or HVP | Ordinary replay of the same operation |
| [Custom calls](custom.md) | Microseconds per scenario for value, gradient and HVP | Expanded formula on the same backend |
| [JIT compilation](jit_compile.md) | Microseconds per fresh plan, by graph, sweep and SIMD width | Compare latency directly across builds |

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

The script prints a Markdown table and appends it to `GITHUB_STEP_SUMMARY`
when set. Use `--no-summary` to skip the append while preparing a baseline.
Positive latency changes mean slower execution. A speedup of `2.0x` means
half the latency of that run's corresponding reference. A dash in the JIT
speedup column indicates that compilation has no interpreted reference.

Expand the byte table to check scratch per worker, the shared slot map
and generated code. Compare the same backend and operation. Byte changes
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

Schema 2 requires all five full seven-sample workloads, including explicit
skip lines for unavailable backends or JIT plans. Smoke runs, incomplete
tables, mismatched checksums and nonfinite measurements are rejected.
Other benchmark tables remain in the original log. Schema 1 reports lack
the three new workloads, so CI starts a fresh baseline with version 2.

- `times` maps each metric ID to its median. For example,
  `vector_math/AVX2/JIT/vectorMath/price_gradient_ns` records the cost of
  price plus gradient and `parallel_sparse/pool_4/portfolio_us` records
  four-worker portfolio latency.
- `speedups` divides the corresponding reference latency by each median.
  JIT construction timings have no speedup entry.
- `bytes` records scratch, shared map and native code sizes separately.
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
