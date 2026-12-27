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
* **Realized volatility** annualizes the Euclidean norm of 24 daily log
  returns. Each input is a simple return `x[i]`, with `u[i] = log1p(x[i])`.
  The benchmark computes `v = sqrt(A * sum(u[i]^2))` for `A = 252/24`.
  The reference uses repeated `hypot` and an independent formula for the
  diagonal and rank-one parts of the Hessian. For direction `d` it checks
  every component against

  ```text
  g[i] = A u[i] / (v (1 + x[i]))
  (H d)[i] = (A (1 - u[i]) d[i] / (1 + x[i])^2 - g[i] dot(g, d)) / v
  ```

  This model exercises native log1p and square-root tangents and packed
  curvature rules. The coupon bond exercises exponential tangents.

Each runner checks every value, gradient and product against the analytic
reference after the warm-up and every timed call. The table shows median
wall-clock nanoseconds per row for one prepared call returning all three
results. Setup, validation and checksum sampling are outside the timer.

The final two rows use the same automatically selected backend with JIT
requested. Compare these rows to measure scaling from one to four workers,
including the calling thread. The timer includes work distribution and
synchronization. The minimum batch size per worker is 256 rows in the normal
run and one row in smoke mode so both exercise the four-worker pool.
Code bytes count generated code once per shared plan. Scratch bytes estimate
the total across workers as `workers × workspaceBytes()`, excluding thread
stacks, scheduling metadata and caller buffers.

Unavailable backends and explicit JIT requests without generated code are
listed as skipped. Pool rows report the actual backend and compilation mode.
The HVP JIT label indicates that native code covers at least part of the
tangent or differentiated reverse sweep. A first JIT label means only the
ordinary forward or reverse pass has a compiled region. Other operations
still use packed or lane-wise rules.
