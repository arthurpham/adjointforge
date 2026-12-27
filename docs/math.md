# Unary math

Use unqualified calls after importing the standard function. Argument-dependent
lookup selects the recorded operation for an active scalar.

```cpp
#include <adjointforge/adjointforge.hpp>
#include <cmath>

template<class T>
T log_return(T change) {
    using std::log1p;
    return log1p(change);
}
```

| Functions | Domain and derivative conventions |
| --- | --- |
| Unary `-`, `exp`, `expm1` | `expm1(x)` preserves small changes near zero. |
| `log`, `log1p` | Require positive `x` and `x > -1`, respectively. |
| `sqrt` | Requires `x >= 0`. At zero, a nonzero incoming adjoint raises `std::domain_error`. |
| `abs` | Uses a zero derivative at zero. |
| `sin`, `cos`, `tan`, `atan` | Angles use radians. |
| `sinh`, `cosh`, `tanh` | `tanh` computes its derivative separately to preserve small tail sensitivities. |
| `erf`, `erfc` | Use `erfc(x)` for the complementary error function. |
| `adjointforge::normal_pdf`, `adjointforge::normal_cdf` | Standard normal density and cumulative probability for active scalars and `double`. |

Domain violations in recorded `log`, `log1p` and `sqrt` raise
`std::domain_error` during evaluation. Use `normal_cdf(-x)` for an upper
tail probability to avoid cancellation in `1 - normal_cdf(x)`. The value
can round to zero while the derivative with a large seed remains representable.

`tests/unary.cpp` checks values against C++ math functions, compares gradients
with central differences, and exercises domain boundaries and tail behavior.

For batch replay the acceleration library offers [optional SIMD math](vector-math.md)
for logarithms, exponentials and the standard normal density and distribution.
