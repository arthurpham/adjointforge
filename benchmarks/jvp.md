# Curve shocks across a bond strip

Build `adjointforge_jvp_benchmark` in Release mode with
`ADJOINTFORGE_BUILD_ACCELERATION=ON`, `ADJOINTFORGE_ENABLE_JIT=ON` and
`ADJOINTFORGE_BUILD_BENCHMARKS=ON`. Run the executable without arguments for
seven samples of 2,051 rows or with `--smoke` for one sample of 67 rows.

Each row contains 31 continuously compounded forward rates and a direction.
The schedule starts with two half-year intervals and continues annually
through year 30. Scenarios alternate among a parallel one-basis-point rise,
a curve twist, a one-basis-point fall in one bucket, a zero shock and
random shocks up to two basis points in magnitude.

The 63 outputs are alternating zero-coupon and fixed-coupon bond prices at
each date, followed by the 30-year par rate. Bonds have face value 100 and
fixed annual coupons ranging from 1.5% to 4.5% by maturity. The calculation
returns each value and the directional change for the same shock without
materializing a 63 × 31 Jacobian.

## Validation and timing

The recorded graph multiplies successive discount factors and accumulates
an annuity. The independent reference integrates the rates directly and
discounts each payment separately. For interval lengths `dt`, rates `r`
and shocks `d`, the discount factor at date `i` and its derivative are

```text
D[i]  = exp(-sum(dt[j] * r[j], j <= i))
dD[i] = -D[i] * sum(dt[j] * d[j], j <= i)
```

The par rate and its shock follow by differentiating
`D[last] + par * sum(dt[j] * D[j]) = 1`. Every warm-up and timed run starts
with NaN destinations and checks all 63 prices or rates and all 63 tangents
per row. The dimensions exercise partial SIMD groups in rows and columns.

The table reports median nanoseconds per row for a prepared call, generated
code bytes and total logical scratch bytes for all workers. Recording, compilation,
workspace setup, validation and checksum sampling are outside the timer.
Unavailable backends and JIT requests that emit no code are skipped.
A JVP JIT label indicates native tangent code. A forward JIT label indicates
native code in the value sweep only.

The last two rows compare one and four workers on the same automatically
selected plan. The four-worker call includes the calling thread. The timer
includes work distribution and synchronization. It excludes pool creation
and worker setup. Both sizes use all four workers, with the minimum rows
per worker reduced to one in smoke mode.
