# SIMD math for log-return options

Configure a Release build with `ADJOINTFORGE_BUILD_ACCELERATION=ON`,
`ADJOINTFORGE_ENABLE_JIT=ON` and `ADJOINTFORGE_BUILD_BENCHMARKS=ON`.
Run `adjointforge_vector_math_benchmark` for seven samples of 2,051 market
scenarios. Add `--smoke` for one sample of 67 scenarios. Both runs include
a partial final block at every SIMD width.

## Portfolio and reference

The portfolio holds 17 European options on dividend-free assets with
lognormal prices. Each pays `N max(log(S_T / K), 0)` at maturity. Maturities
range from six months to 4.5 years. Each option has its own spot `S`,
annual volatility `v` and effective annual interest rate `r`, giving 51
independent inputs. Rates and volatilities use decimal units.

Use `--wide` to repeat the 17 maturities ten times, with independent
market inputs for all 170 options. This gives 510 inputs and more than
4,096 non-input nodes, exercising compact forward and reverse storage
on AVX2 and AVX-512. The larger book uses 211 scenarios per sample
to keep the total number of option valuations similar. Run
`--wide --smoke` for one sample of 19 scenarios. Both sizes include
a partial block at every SIMD width.

The first scenario sets spots equal to strikes and rates to zero. A fixed
seed generates the remaining scenarios with spot between 75% and 125%
of strike, volatility between 12% and 40%, and rates from -1.5% to 5.5%.

The recorded function sums option prices. For each option, `m` and `w`
are the mean and standard deviation of the terminal log return relative
to strike. The formula uses all five operations covered by `vectorMath`.

```text
g = T log1p(r)
D = exp(-g)
w = v sqrt(T)
m = log(S / K) + g - w² / 2
z = m / w
F = normal_cdf(z)
f = normal_pdf(z)
q = m F + w f
P = N D q
```

The independent scalar reference computes the discount by raising
`1 + r` to the power `-T`, uses separate logarithms for spot, strike and
discount, and evaluates the normal CDF via `erfc`. It uses `long double`,
which has double precision on MSVC. Since `dq = F dm + f dw`, the analytic
partials are

```text
dP/dS = N D F / S
dP/dv = N D sqrt(T) (f - w F)
dP/dr = N D T (F - q) / (1 + r)
```

## Reading the results

The scalar row is a baseline. Compare `standard` and `vectorMath` at each
available SIMD width within the same compilation mode. The pair uses
identical scenarios and alternates execution order. If either plan emits
no native code, the benchmark skips that JIT pair.

- **Price ns** is the median time per scenario for the portfolio price.
- **Price+g ns** includes the price and all 51 or 510 partials.
- **Price err** and **Grad err** show the largest errors scaled by
  `1 + abs(reference)` so the comparison also works near zero. The price
  column covers both evaluation paths.

Each plan reuses separate value-only and gradient workspaces. Timing
excludes setup, one warm-up, reference evaluation, checks and checksum
sampling. Every call starts with NaN destinations. Every requested output
is checked after each call, including warm-up. Nonfinite results and
scaled errors above `2e-11` fail the run.

`MathMode::standard` is the default. The math column shows the requested
mode. Individual operations can still use scalar math. These measurements
cover moderate inputs. Check the accuracy and speed of the opt-in mode
on your own portfolio before adopting it.
