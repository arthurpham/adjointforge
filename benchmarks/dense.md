# Dense basket option Hessian

Build `adjointforge_dense_benchmark` in Release mode with
`ADJOINTFORGE_BUILD_ACCELERATION=ON`, `ADJOINTFORGE_ENABLE_JIT=ON` and
`ADJOINTFORGE_BUILD_BENCHMARKS=ON`. Run the executable without arguments for
seven samples of 32 scenarios or with `--smoke` for one sample of two.

The call pays the excess of the equal-weight geometric mean of 33 stocks
over a strike of 100 at 18 months, floored at zero. Stocks follow correlated
lognormal dynamics with no dividends, common volatility 25%, pairwise
correlation 0.4 and a 3.5% continuously compounded risk-free rate. The
recording multiplies spots scaled by the strike. The benchmark keeps spots
between 67 and 133 to bound that product.

The reference uses the average log spot to compute the basket forward
`F`. Let `delta` and `gamma` denote the first and second derivatives of the
discounted call with respect to `F`. For `n = 33` and spot `S[i]`, the
closed-form checks are

```text
Fi  = F / (n S[i])
Fij = Fi (1/n - indicator(i == j)) / S[j]
Hij = gamma Fi Fj + delta Fij
```

A warm-up checks every entry in every matrix. The 33rd column exercises a
partial final group at each SIMD width. Each runner reports the median
microseconds per full Hessian, including a sampled checksum. Recording,
compilation, workspace allocation and validation are outside the timer.

The scalar baseline uses `SecondOrder::hessian`. Accelerated runners use
`HvpAccelerator::hessian`. The label `HVP JIT` indicates generated code for
at least part of the second-order sweeps. `first JIT` indicates generated
code only for first-order work. Unavailable backends and requests with
no generated code are listed as skipped.
