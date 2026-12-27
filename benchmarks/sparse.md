# Sparse Jacobian of a forward rate strip

Build the header-only benchmark in Release mode.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_sparse_benchmark
./build-bench/adjointforge_sparse_benchmark
```

With a Visual Studio generator, run `.\build-bench\Release\adjointforge_sparse_benchmark.exe`.
Use `--smoke` for 19 contracts, two curves and one timing sample.

## Pricing model

The full benchmark prices 1,024 one-week forward contracts with unit
notional using 1,025 independent continuously compounded zero rates.
Each contract receives floating interest and pays fixed interest at
2.5% per year, both at the end of the week. The first contract starts
one week from today. The accrual fraction `h` is 1/52.

For row `i`, let `t` and `u` be the start and end times in years. Define
`a = t × r[i]` and `b = u × r[i+1]`. The recorded price is the difference
between two discounted amounts.

```text
price = exp(-a) - (1 + 0.025 h) exp(-b)
∂price / ∂r[i]   = -t exp(-a)
∂price / ∂r[i+1] =  u (1 + 0.025 h) exp(-b)
```

Each row has two nonzero entries. Neighboring rows share one rate and
cannot use the same reverse sweep. Even and odd rows form two groups
with disjoint dependencies inside each group. The dense implementation
runs one reverse sweep per contract.

## Validation and timing

Before timing, the benchmark reuses the same workspaces across 16 curves
spanning negative and positive rates. It checks every price against
`exp(-b) × (expm1(b-a) - 0.025 h)`, which forms the forward interest first.
It checks both analytic sensitivities in every row, all dense zeros, the
compressed sparse row (CSR) offsets and column indices, and the number
of sweeps. A greedy traversal of this path can use two or three colors.

Each result is the median of seven single-threaded passes, in microseconds
per curve. The runners alternate which goes first. Both timings include
input loading, forward replay, price collection, Jacobian evaluation and
a sampled checksum. Recording, workspace allocation and validation are
outside the timer. Sparse plan construction is reported separately.

Each dense result contains 1,049,600 derivatives (8,396,800 bytes).
Each sparse result contains 2,048 derivatives (16,384 bytes). Add the
reported CSR index storage once per shared plan. These figures measure
Jacobian output storage only. Prices, graph data, coloring metadata,
workspaces and allocator overhead are separate. Models with more overlap
between rows may need many more sweeps and can see smaller savings.
