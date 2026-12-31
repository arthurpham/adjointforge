# Fused polynomial portfolio

Configure a Release build with `ADJOINTFORGE_BUILD_ACCELERATION=ON`,
`ADJOINTFORGE_ENABLE_JIT=ON` and `ADJOINTFORGE_BUILD_BENCHMARKS=ON`.
Run `adjointforge_fused_benchmark` for seven samples of 2,051 rows or add
`--smoke` for one sample of 67 rows. Both sizes exercise partial SIMD groups.

## Model

A polynomial regression proxy combines 17 standardized factors. The weights
alternate between long and short positions. Adjacent factors interact, with
the final factor paired with the first. For zero-based indices the model is

```text
p(x) = x^6 + x^5 + 0.125 x^3 - 1.25 x^2 - 0.75 x + 0.25
w[i] = (-1)^i (1 + i/16)
V = sum(w[i] p(x[i]) + x[i] x[next])
```

The graph evaluates each polynomial by Horner's method starting with
`fma(x, x, x)`. Four more explicit `fma` operations apply the remaining
coefficients. Two fused accumulations add the weighted polynomial and
the cross term to the portfolio. A fixed seed generates factor levels
in [−0.875, 0.875] and independent directions in [−0.01, 0.01].

Add `--repeated` to evaluate each weighted leg with
`fma(leg, w[i] - 1, leg)` before adding it to the portfolio. Odd indices
swap the first two operands. This variant exercises both orders of a
repeated addend on the same polynomial and input rows. The accumulation
order changes, so compare timings for a given variant across builds.

## Reference and timing

The independent reference expands the polynomial into powers of each
factor. The gradient and Hessian-vector product for a direction `d` are

```text
g[i]     = w[i] p'(x[i])  + x[prev] + x[next]
(H d)[i] = w[i] p''(x[i]) d[i] + d[prev] + d[next]
```

The directional derivative is the dot product of `g` and `d`. Each warm-up
and timed call starts with NaN destinations. All outputs are checked after
each call, including the final partial group.

| Operation | Results per row |
| --- | --- |
| value | Portfolio value using a value-only workspace |
| gradient | Value and 17 gradient entries |
| JVP | Value and one directional derivative |
| HVP | Value, gradient and 17 Hessian-vector product entries |

The table shows median nanoseconds per row for one prepared batch call
and the native code size of the associated plan. The value and gradient
cases share a plan. The timer excludes graph recording, compilation,
workspace creation, validation and checksum sampling. Compare the same
operation across runners on the target hardware. A JIT label indicates
that the plan contains generated code. Some operations may still use the
interpreter. The benchmark skips unavailable SIMD backends and JIT requests
that emitted no native code.
