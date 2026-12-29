# Parallel sparse Jacobians for a bond portfolio

Build the benchmark with the optional acceleration library in Release mode.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_parallel_sparse_benchmark
./build-bench/adjointforge_parallel_sparse_benchmark
```

For Visual Studio, run `.\build-bench\Release\adjointforge_parallel_sparse_benchmark.exe`.
Use `--smoke` for eight issuers, 33 bonds per issuer, eight annual rate
inputs per issuer, two market scenarios and one timing sample.

## Portfolio and sparsity

The full portfolio has 128 issuers. Each has 49 annual coupon bonds with
face value 100 and maturities from one to 20 years. Each issuer has an
independent zero curve of 20 continuously compounded annual rates.
The graph reuses discount factors and running coupon annuities within
each issuer. Eight market scenarios vary the level of all curves while
preserving issuer spreads and the maturity profile.

The [sparse Jacobian](../docs/sparse.md) has 6,272 rows, 2,560 columns and
65,804 stored entries. Every bond uses its issuer's first rate. Two bonds
of the same issuer therefore need distinct reverse sweeps. Bonds from
different issuers share no rate inputs. The coloring uses 49 sweeps with
128 bonds per sweep. This odd sweep count tests uneven distribution
between two and four workers.

## Independent checks

Before timing, the benchmark checks the sweep count, every row offset and
every column index in the compressed sparse row pattern. Each bond's row
contains one column per payment year up to its maturity, in increasing order.

For a payment of `C` in year `t` at rate `r`, the reference calculation adds
`C exp(-t r)` to the price and stores `-t C exp(-t r)` in that rate's column.
The final payment includes the principal. The benchmark checks every price
and derivative against these direct cash-flow formulas after each warm-up
and timed evaluation. It resets all output buffers to quiet NaNs before each
call so an omitted write fails validation.

## Reading the results

The serial runner uses one prepared `SparseJacobian` workspace. The remaining
runners each prepare a `ParallelSparseJacobian` with one, two or four workers
and a minimum of one sweep per worker. Every runner evaluates one entire
portfolio at a time. Parallelism is across reverse sweeps within a single
market scenario.

The table reports median microseconds per portfolio over seven passes. Each
pass averages eight calls, one per scenario. The timer includes evaluation,
dispatch and synchronization. It excludes recording, plan preparation,
workspace and pool construction, buffer resets, verification and checksums.
A speedup above one indicates lower latency than serial replay. Compare
the one-worker pool with serial replay to assess pool overhead.

Workspace bytes come from each runner's `workspaceBytes()`. Budget separately
for the shared graph and plan, thread stacks, caller buffers and allocation
overhead. Compare latency and memory on the target machine before selecting
the worker count.

## Long projection

The second table compares ordinary sparse evaluation and
[checkpointed sparse replay](../docs/sparse.md#long-graphs). Eight
accounts each have an opening balance and daily deposit. Each updates
its balance for nine periods of 1,024 days, reporting one result per
period. With a fixed daily growth factor `a = 1 + 1/65536`, each step
performs `balance = a * balance + deposit`. The smoke test shortens a
period to 32 days.

Each row has two partial derivatives. At day `t` these are `a^t` with
respect to opening balance and `(a^t - 1)/(a - 1)` with respect to the
deposit. The reference uses `expm1` for the numerator. The benchmark
checks these partials, values and CSR layout, including each of the
nine disjoint row groups. It times one Jacobian after warm-up and
reports the median of seven calls.

The one-worker rows use the header-only API directly. Four-worker rows
use persistent pools. Compare the same worker count for latency and
storage. Add the reported shared slot map once to each checkpointed
storage figure. All modes share the same graph and sparse pattern,
which are excluded from the workspace figures.
