# Batched Hessian-vector products

Use a Release build with `ADJOINTFORGE_BUILD_ACCELERATION=ON`,
`ADJOINTFORGE_BUILD_BENCHMARKS=ON` and `ADJOINTFORGE_ENABLE_JIT=ON`.
Run `adjointforge_hvp_benchmark` for seven samples of 2,051 rows or add
`--smoke` for one sample of 67 rows. Both sizes exercise a partial SIMD group.
Each row has 24 inputs and its own direction, generated with a fixed seed.

* **Tracking variance** uses a market factor, four sector factors and
  independent asset risk. Cash offsets the net weight difference. The
  recorded graph sums squared exposures.
  The reference builds covariance entries directly and checks the value
  `aᵀ C a`, gradient `2 C a` and product `2 C d` for active weights `a`
  relative to an equal-weight benchmark and direction `d`.
* **Coupon bond** uses 24 half-year forward rates and a 3.5% annual coupon.
  The graph discounts backwards. The reference discounts each payment
  directly. Each discounted payment `p` contributes `-0.5 p` to each
  preceding rate's derivative and `0.25 p` times the cumulative direction
  through its date to the corresponding product entries. Positive rates
  keep discount factors bounded by one.

Each runner first checks every value, gradient and product against the
analytic reference. The table shows median nanoseconds per row for one
prepared call returning all three results, plus SIMD width and reported code
and workspace sizes in bytes. Setup, validation and checksum sampling are
outside the timer. Unavailable backends and JIT runs without generated code
are listed as skipped.

The HVP JIT label indicates that native code covers at least part of the
tangent or differentiated reverse sweep. A first JIT label means only the
ordinary forward or reverse pass has a compiled region. Other operations
still use packed or lane-wise rules.
