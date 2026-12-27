# SIMD logarithms and normal distributions

Link [the acceleration library](acceleration.md) and choose a policy per
execution plan. The same choice works with the SIMD interpreter and JIT.

```cpp
#include <adjointforge/acceleration.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto spot = r.input(), strike = r.input();
    const auto d = log(spot / strike) / 0.2;
    const auto f = r.finalize({af::normal_cdf(d), af::normal_pdf(d)});
    af::Accelerator a(f, af::Backend::automatic, af::Compilation::jit,
                      af::MathMode::vectorMath);
    auto w = a.createWorkspace();
    std::vector<double> points(66, 100.0), values(66), gradient(66);
    a.evaluate(w, points, 33, values, &gradient, 0);
    return values[0] == 0.5 && gradient[0] > 0 ? 0 : 1;
}
```

| Math mode | Packed approximations |
| --- | --- |
| `standard` (default) | None |
| `vectorExp` | [Exponential](acceleration.md#optional-simd-exponential) |
| `vectorMath` | Exponential, `log`, `log1p`, `normal_pdf`, `normal_cdf` |

The policy is the fourth argument to an accelerator or [plan cache](cache.md)
lookup. For a [tuning call](tuning.md), pass it after the options. Plans
report the request through `mathMode()`. A JIT plan still calls packed
kernels at operations outside its native arithmetic regions.

## Accuracy and fallback

* Logarithms split a positive normal argument into a power of two and a
  mantissa near one. An odd series for the inverse hyperbolic tangent
  through degree 21 evaluates the reduced logarithm. `log1p` uses the
  original input near zero, preserves signed zero and compensates for
  rounding in the sum elsewhere. Subnormal arguments and domain errors
  use the standard lane path.
* Normal PDF uses a packed exponential through 36 standard deviations.
  Normal CDF evaluates the smaller tail directly through eight standard
  deviations. The central approximation for magnitudes below 2⁻¹⁸ is
  linear. Reverse and tangent derivatives use the analytic normal rules.
  When a second derivative loses intermediate range, exponent-scaled
  scalar arithmetic recovers representable results.
* One outlier sends the group for that operation through the standard
  lane path. Scalar backends and partial scenario groups always use
  standard math. The default floating-point environment is required.
  Keep standard mode for sensitive comparisons or cancellation. The
  computed low bits can change with the selected vector width or row order.

The tests allow three units in the last place for sampled logarithm
values and a relative error of 4 × 10⁻¹⁴ for sampled normal values and
derivatives. Those tolerances apply to the regression set. Validate
representative inputs and tails before deployment. See the [pricing
benchmark](../benchmarks/vector_math.md) for a comparison with standard math.

## Normal CDF coefficients

For nonnegative z let R(z) = exp(z²/2) Φ(−z). The polynomials P and Q
in `src/vector_math.hpp` solve P(z) = R(z) Q(z) with degrees 10 and 11,
Q(0) = 1, at these 22 interpolation points.

```text
0  0.0447  0.1777  0.3961  0.695  1.0678  1.506  2  2.5386  3.1099  3.7011
4.2989  4.8901  5.4614  6  6.494  6.9322  7.305  7.6039  7.8223  7.9553  8
```

To reproduce the coefficients use high precision (125 decimal digits)
for the linear solve. Evaluate R by its power series with coefficients
a₀ = 1/2, a₁ = −1/√(2π), aₙ = aₙ₋₂/n for n ≥ 2. Round each solution
coefficient to binary64 only after solving. Both polynomials have
positive coefficients over this half of the distribution.
