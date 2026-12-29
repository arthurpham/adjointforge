# Packed reverse benchmark

The [projection](packed_reverse.cpp) compounds a balance and adds a
payment 4,096 times in each of 4,096 scenarios. Each worker returns the
final balance and its derivatives with respect to the opening balance,
growth factor and payment. The growth factor is one. The opening balance
and payment vary by row. Binary fractions keep every result exact.

The benchmark checks every value and derivative against a direct
calculation after each call. For n steps, starting balance b and payment p,
the growth derivative is the sum of opening balances, n b + n(n−1) p / 2.
The other derivatives are 1 and n.

```sh
cmake -S . -B perf -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON
cmake --build perf --config Release --target adjointforge_packed_reverse_benchmark
./perf/adjointforge_packed_reverse_benchmark
```

On Visual Studio, add `-A Win32` or `-A x64` in separate build directories.
Run `.\perf\Release\adjointforge_packed_reverse_benchmark.exe`. Use `--smoke`
to check 257 steps and 67 rows, including a scalar tail on SIMD backends.

One and four workers share one plan. The numbers are medians of seven
wall-clock samples after a warm-up, alternating the pool order. Dispatch
and result writes are timed. Allocation, planning, verification and
printing happen outside the timer.

`Workspace_bytes` is each pool's total logical numeric scratch.
Scalar tails reuse the packed buffers. The 8,195-node graph needs five packed adjoints with
[slot reuse](../docs/acceleration.md#packed-reverse-storage). Three slots
hold input gradients. Two hold the incoming seed and the next intermediate.
The shared map occupies 32,780 bytes for this graph on a SIMD plan. Add
that once to the pool size. Scalar replay has no map.

These counters exclude input and result arrays, the graph, runtime and
thread stacks. Generated code is listed separately before page rounding.
Use the [peak memory benchmark](peak.md) to measure one configuration
per process. Both pools remain alive here to exclude startup costs.
