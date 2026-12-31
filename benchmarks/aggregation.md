# Compact aggregation benchmark

The [exposure example](aggregation.cpp) computes 553 totals and 36
sensitivities over 16,384 scenarios. For each of 12 dates the model has a
mark and discount factor depending on a shock and three common parameters.
It reports the mark, positive part, square, discounted mark, squared
discounted mark and 41 cumulative counts. The first graph output totals
the discounted positive marks. A direct formula verifies the derivative
of this objective with respect to each common parameter. It also checks
each threshold with a separate inclusive comparison.

```sh
cmake -S . -B perf -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON
cmake --build perf --config Release --target adjointforge_aggregation_benchmark
./perf/adjointforge_aggregation_benchmark
```

Configure Visual Studio with `-A Win32` or `-A x64` and run
`.\perf\Release\adjointforge_aggregation_benchmark.exe`. Use `--smoke` for
a short test of 515 scenarios including incomplete SIMD blocks.

| Method | Recorded outputs | Aggregation |
| --- | ---: | --- |
| Expanded | 553 | Record all fields, including indicators, and sum them with a one-worker reducer |
| Manual | 25 | Compute the fields and bin counts in caller code from batches of 32 compact rows |
| Native | 25 | Prepare a compact [aggregation](../docs/reduction.md#compact-aggregation) with one worker |
| Native4 | 25 | Use the same layout with four workers, including the caller |

Each method uses eight groups and the same deterministic samples. All
measurements include generation, forward and reverse sweeps, accumulation
and the final fold. The benchmark rotates the run order and reports the
median of seven samples after warm-up. It excludes setup and verification.
Generated code size and logical scratch are separate. Scratch includes
batch staging and partial results, and excludes the graph, thresholds,
descriptors, caller inputs and destinations, and thread stacks.

The expanded graph includes 492 selections between zero and one. Their
comparisons need no derivative updates. Compact reverse storage uses
602 adjoint slots for this graph, down from 1,060. This saves 458 packed
vectors per worker. The forward comparisons still include exact ties,
and the positive-part selections still propagate the active branch.

Manual aggregation reuses one partial result. The reducer reserves all
eight group results so the caller can request them without allocating
during evaluation. This can raise scratch for a small graph with many
statistics. The [loop benchmark](reduction.md) isolates the cost of
simple sums when the graph has a wider shared input prefix.
