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
SSE2 keeps the 32,780-byte reverse map. AVX2 and AVX-512 use a second
map for the forward pass. They retain the three inputs, 4,096 balances
and 128 temporary products, for 4,227 primal vectors before JIT constants.
Add the shared maps once to the pool size. Scalar replay has no map.

Run the same executable with `--sums` to replace each multiplication by
an addition. This keeps the graph size and number of scenarios fixed.
Each step adds one plus the payment and the two increment derivatives
both equal the step count. The intermediate balances have no reverse
readers, so the scalar recovery reserve sets the size of the packed
value buffer. Use `--sums --smoke` for the same graph with 67 rows.

These counters exclude input and result arrays, the graph, runtime and
thread stacks. Generated code is listed separately before page rounding.
Use the [peak memory benchmark](peak.md) to measure one configuration
per process. Both pools remain alive here to exclude startup costs.
