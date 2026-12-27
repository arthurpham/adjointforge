# Second-order curve risk benchmark

Build from the repository root with a C++17 compiler.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_second_order_benchmark
./build-bench/adjointforge_second_order_benchmark
```

With Visual Studio, add `-A x64` or `-A Win32` when configuring a fresh directory.
Run `.\build-bench\Release\adjointforge_second_order_benchmark.exe` in
PowerShell. Use `--smoke` for two test curves and one timing sample.

## Pricing and risk

Three fixed-rate bonds have signed principal amounts of +1,000, −800 and +500,
maturities of 5, 10 and 30 years and annual coupon rates of 3%, 4% and 4.5%.
The recorded model discounts the net payments backwards with 30 one-year
effective forward rates. The base curve rises from 2% to 4.5%. Additional
scenarios shift the curve in parallel, including negative short rates.

The chosen direction `v` twists the curve linearly from +1 basis point at the
short end to −1 basis point at the long end. The program reports the base
price, the linear change `gradient · v` and the quadratic correction
`0.5 * v · (H v)`. Add both changes to the price for a second-order estimate
under the twist. A single Hessian-vector product (HVP) supplies `H v`.

## Independent checks

A separate calculation accumulates discount factors in chronological order.
Let `A[i]` denote the sum of discounted payments from year `i` to maturity,
and let `r[i]` be the forward rate for that year. The price is the sum of
all discounted payments. The sensitivities follow from differentiating
the product of one-year discount factors.

```text
gradient[i] = -A[i] / (1 + r[i])
H[i,j]      = A[max(i,j)] / ((1 + r[i]) * (1 + r[j]))    for i != j
H[i,i]      = 2 * A[i] / (1 + r[i])²
```

Before timing, the program compares the price, all 30 gradient components,
all 900 Hessian entries and all 30 HVP components with this reference on
every curve. The absolute tolerance is `1e-10 * (1 + abs(reference))`.

## Reading results

The default reports median microseconds per curve over seven samples of 64
curves. The HVP call returns the price, gradient and product. The dense call
writes the entire Hessian in row-major order. The ratio describes the cost
of obtaining every pairwise sensitivity compared with one chosen direction.
Setup, validation and buffer allocation are outside the timed loops. Each
loop samples a different result for its checksum, so the two checksums have
different meanings.
