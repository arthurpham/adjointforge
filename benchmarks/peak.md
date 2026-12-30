# Peak memory by operation and worker count

For replay, [this driver](peak.cpp) runs one interpreted plan and one
pool per process. Each of 129 scenarios starts with a different balance and
applies a unit growth factor and unit payment 65,536 times. The recorded
graph has 131,075 nodes. The last row exercises the scalar tail on SIMD
backends. A single worker and four workers price the same rows.

```sh
cmake -S . -B perf -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON
cmake --build perf --config Release --target adjointforge_peak_benchmark
for operation in values reverse jvp hvp
do
    ./perf/adjointforge_peak_benchmark "$operation" 1
    ./perf/adjointforge_peak_benchmark "$operation" 4
done
```

With Visual Studio, configure separate directories with `-A Win32` and
`-A x64`. For example, run
`.\perf\Release\adjointforge_peak_benchmark.exe reverse 4`.
Append `--smoke` for a 257-step correctness check.

Each process warms up, measures three calls, verifies every row after
each call and reports the median time. For opening balance b and n steps,
the final value is b + n. Its derivatives with respect to the opening
balance, growth factor and payment are 1, nb + n(n−1)/2 and n.
The direction increases only the payment. The JVP is n and the HVP is
(0, n(n−1)/2, 0). All expected values are exact in double precision.

| Column | Meaning |
| --- | --- |
| `Workspace_bytes` | All prepared worker buffers for the selected operation, including space for scalar recovery. |
| `Map_bytes` | Shared forward and reverse maps, counted once even in a price-only pool. |
| `Peak_process_bytes` | High-water mark through verification, including graph preparation, caller buffers, thread stacks as touched and runtime overhead. |
| `Median_ms` | Wall time per call including dispatch and output writes. |

Windows reports `PeakWorkingSetSize`. Linux reports `VmHWM` from
`/proc/self/status` in bytes after converting from KiB. An unavailable
counter prints `unavailable`. OS accounting and page residency vary.
Repeat in fresh processes on the same host and compare like operations
and backends. The two logical byte counts are components of the process
footprint. Do not add them to the reported peak.

The [measurement target](README.md#run-the-acceleration-suite) runs
these eight cases, the activation test and both compilation cases
serially in fresh processes. CI saves the readings in the [byte
table](tracking.md#read-the-comparison) and the raw log. Use the same
backend, platform and CPU when comparing measurements across revisions.

## Activating workers

Run `./perf/adjointforge_peak_benchmark ramp 4` to prepare a four-worker
reverse pool once. A minimum grain of 32 activates one worker for 32
rows, two for 64 and four for 128. Each phase stays on the same pool.
`Pool_ms` measures construction. `First_ms` includes the first use of
the newly participating workers. `Median_ms` measures the next three
calls at that size. All calls check the same analytical derivatives.

The workspace budget is fixed throughout. Process peaks are cumulative
and can grow as workers touch their arrays. Repeat in fresh processes
and include pool creation and first use when budgeting for startup.
Allocator and OS behavior can change residency, even for the same
configured worker count.

## Concurrent JIT construction

Configure with `-DADJOINTFORGE_ENABLE_JIT=ON` and run each command in
a fresh process.

```sh
./perf/adjointforge_peak_benchmark compile 1
./perf/adjointforge_peak_benchmark compile 4
```

This mode records the same graph once. One or four threads start
independent cold JIT builds at a common signal. `Build_ms` is elapsed
wall time from that signal until all plans are collected. `Code_bytes`
and `Map_bytes` are totals across the independently constructed plans.
The process peak is read while all plans are live, before any evaluation
workspace is created. The driver then checks one full SIMD block per
plan. It reports an unavailable compiler if a plan fell back to the
interpreter. Use several fresh runs to observe the effect of scheduling.

Each build deliberately bypasses the [plan cache](../docs/cache.md).
Production callers can share one immutable plan for the same graph,
backend and configuration.
