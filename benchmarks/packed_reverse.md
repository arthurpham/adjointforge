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
map for the forward pass. They retain three inputs and 4,096 balances,
for 4,099 primal vectors before JIT constants. Each product feeds only
the next addition, so it shares the destination of the new balance.
This saves 128 temporary vectors per worker, 4 KiB on AVX2 or 8 KiB on
AVX-512, compared with reserving a full region of product slots.
Add the shared maps once to the pool size. Scalar replay has no map.

Run the same executable with `--sums` to replace each multiplication by
an addition. This keeps the graph size and number of scenarios fixed.
Each step adds one plus the payment and the two increment derivatives
both equal the step count. The intermediate balances have no reverse
readers, so the scalar recovery reserve sets the size of the packed
value buffer. Use `--sums --smoke` for the same graph with 67 rows.

Use `--mixed` to alternate operand order over 4,097 steps. Each group
of four scenarios uses growth factors 1, −1, +0 and −0. At −1 a pair of
steps restores the opening balance. At zero the last payment determines
the balance and the previous payment determines its growth derivative.
The driver checks all three derivatives and the balance against closed
forms after every call. `--mixed --smoke` keeps the compact graph and
uses 67 rows to exercise a scalar tail.

Use `--coupons` for a separate sensitivity to each of 1,024 payments
on 1,027 paths. The 1,026 inputs include the opening balance and growth
factor. Payments start at equal amounts within each path. At unit growth
each individual payment derivative equals one. The benchmark verifies
all of them along with the growth and opening balance derivatives.
`--coupons --smoke` uses 257 payments and 67 paths.

Use `--pairs` to pay each of 1,024 coupons in two consecutive periods
on 1,027 paths. With unit growth each coupon sensitivity is two. The
growth sensitivity adds the opening balances of both periods in each
pair. Payments vary by path and by pair. This case checks that a second
contribution to the same input can reuse the first one.
`--pairs --smoke` uses 257 coupons, 514 periods and 67 paths.

Use `--ladder` to differentiate each growth factor and each payment
independently over 2,049 steps. The 515 paths each have 4,099 inputs.
Growth factors are one and payments vary by date and path. Each
growth derivative equals the balance at the start of its period.
The driver checks all derivatives and the final balance after each
call. `--ladder --smoke` keeps the compact graph and uses 67 paths.
This case exercises the signed displacement boundaries of AVX-512
loads and stores across many consecutive workspace slots.

These counters exclude input and result arrays, the graph, runtime and
thread stacks. Generated code is listed separately before page rounding.
Use the [peak memory benchmark](peak.md) to measure one configuration
per process. Both pools remain alive here to exclude startup costs.

## Netted forward exposure

The [exposure driver](packed_exposure.cpp) prices 128 forwards at each
of 20 dates. It takes the positive part of each net value, discounts it
and averages over dates. The benchmark supplies 8,195 deterministic
rows of synthetic forward prices, including a zero-exposure tie. These
rows exercise a pricing kernel in isolation. They do not simulate the
dynamics of a calibrated market.

Each strike has a symmetric partner with the same quantity about a
forward price of 100. The total quantity per date is 176. This gives
a closed-form check of every result and all 20 derivatives per row,
including the zero derivative at the tie. The graph records the trades
individually to exercise adjacent arithmetic instructions and transitions
between compiled and interpreted code.

After configuring the build above, run the following.

```sh
cmake --build perf --config Release --target adjointforge_packed_exposure_benchmark
./perf/adjointforge_packed_exposure_benchmark
```

With Visual Studio, use the executable in perf/Release. The smoke test
uses 67 rows and one warm sample. Full measurements report the median
of seven warm calls per configuration. Pool creation, graph recording,
compilation, verification and input generation are outside the timer.
The table reports actual mode, selected SIMD backend, worker count,
graph nodes, generated bytes, shared map bytes, pool scratch and total
call time. If compilation falls back, both rows for that worker count
show the interpreter.

## Discounted exposure

The [discount driver](discount_exposure.cpp) discounts 48 payments on
each of 16 observation dates. Four shared curve rates and a generated
shock per date determine the discount factors. A fixed strike offsets
the payments. The reducer sums each date's net value and positive part,
the average positive exposure across dates, and its four curve derivatives.
All sums are unnormalized across the 8,195 synthetic paths.

The discrete shock generator has 64 possible levels. A separate table
uses standard exponentials and the analytical sensitivity of each payment
to check all 33 sums and four gradients. The driver also verifies that
changing the worker count gives identical sums and gradients for a fixed
group count and math mode.

```sh
cmake --build perf --config Release --target adjointforge_discount_exposure_benchmark
./perf/adjointforge_discount_exposure_benchmark
./perf/adjointforge_discount_exposure_benchmark --uneven
```

The default uses eight groups. `--uneven` uses five groups to show how
four workers handle an uneven division of work. Both run standard and
vector math with one and four workers. Add `--sweep` after the optional
`--uneven` to include two and three workers and check every result against
the one-worker sums and gradients for that layout. For example, run
`./perf/adjointforge_discount_exposure_benchmark --uneven --sweep`.
Each median covers seven warm calls
including path generation, reduction and the final fold. Setup and
verification are outside the timer. `--smoke` uses 137 paths and one
warm sample. On Visual Studio the executable is in `perf/Release`.

Use `--wide` after the optional `--sweep` to assign a separate curve
parameter to each payment on each date. For example, run
`./perf/adjointforge_discount_exposure_benchmark --sweep --wide`.
The 768 parameters start at the corresponding bucket rates. This keeps
the same exposure values and checks all 768 sensitivities individually
against the analytical table. The wider input and gradient arrays also
test the cost of accumulating and combining many independent gradients.

Use `--scaled` before `--smoke` or at the end of a full run to exercise
the checked pullback in every block. For example, run
`./perf/adjointforge_discount_exposure_benchmark --uneven --sweep --scaled`.
This stress case adds a term with value `1e300 * exp(-760)` at the base
market, with a slope of `1e30` in the exponent for the first rate.
The exponential rounds to zero. Its sensitivity remains measurable
and is checked independently by combining the factors in log space.
The ordinary benchmark has no such term.

### Conditional payment ratios

Run `adjointforge_packed_exposure_benchmark --ratios` to compare all,
alternating and no exercised paths for 257 conditional payments on 4,099
paths. Each payment divides an amount by an active basis times a factor
cycling through 1, 2, 4 and 8. The alternating case mixes zero and nonzero
seeds within each SIMD block. Each call checks the price and all three
derivatives against the sum of reciprocal factors. The interpreter and
JIT rows use one and four workers. Add `--smoke` for 67 paths and one sample.
