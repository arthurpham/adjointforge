# SIMD exponential pricing benchmark

Configure an optimized build with `ADJOINTFORGE_BUILD_ACCELERATION=ON`,
`ADJOINTFORGE_ENABLE_JIT=ON` and `ADJOINTFORGE_BUILD_BENCHMARKS=ON`.
Run `adjointforge_vector_exp_benchmark` for seven samples of 2,051 curves
or add `--smoke` for one sample of 67 curves. Both sizes leave a partial
final SIMD block.

## Workload

A 30-year fixed-rate bond has face value 100 and an annual coupon of 4%.
It pays two quarterly coupons in the first half year, followed by 59
semiannual coupons and principal at maturity. Each date has its own
continuously compounded zero rate. The benchmark records 61 ordinary
`exp` operations, one per discounted cash flow.

The first curve is flat at zero, with a price of 220. The rest vary level,
slope and individual rates using a fixed seed. Rates include both signs.
For a payment `C[i]`, date in years `T[i]` and decimal rate `r[i]`,

```text
PV[i] = C[i] exp(-T[i] r[i])
price = sum(PV)
gradient[i] = -T[i] PV[i]
```

The reference uses two half-period discounts and accumulates the price in
`long double`, which has double precision on MSVC. Every warm-up and timed
call starts with NaN destinations. The benchmark checks every price and
all requested gradient entries after each call. All references are
nonzero. A relative error above `1e-12` or a nonfinite result fails the run.

## Reading the results

The scalar row uses standard math. At each available SIMD width, compare
`standard` and `vectorExp` within the same compilation mode. The pair uses
identical inputs and alternates execution order. Each mode has a prepared
value-only workspace and a separate gradient workspace. A JIT pair is
skipped if either plan emits no native code.

- **Price ns** is the median time per curve for the value alone.
- **Price+g ns** includes the value and all 61 zero-rate derivatives.
- **Price err** and **Grad err** are the largest relative errors over all
  calls, including warm-up. The price column covers both evaluation paths.

Recording, compilation, allocation, reference evaluation, validation and
checksum sampling are outside the timer. The math column identifies the
requested mode. Partial blocks can still use scalar math.
`MathMode::standard` is the default. Use `MathMode::vectorExp` explicitly
after checking the sensitivity of your model to small numerical differences.
These curve measurements cover a moderate exponent range. They do not
establish an error bound across all finite inputs.
