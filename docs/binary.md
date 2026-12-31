# Binary math

The functions `pow`, `atan2`, `hypot`, `min` and `max` accept two recorded
scalars or a recorded scalar and a `double` in either order. For generic
models, import the standard function and use an unqualified call. The compiler
selects the AdjointForge overload when an argument is an `adjointforge::Scalar`.

```cpp
#include <adjointforge/adjointforge.hpp>
#include <cmath>

template<class T>
T discount(T rate, double years) {
    using std::pow;
    return pow(1.0 + rate, -years);
}
```

## Domains and derivatives

- `pow(base, exponent)` requires a positive base when the exponent depends
  on a recorded input, even when its current value is an integer. A fixed
  exponent allows a negative base for integer powers. At a zero base a
  fixed negative exponent is invalid. The fixed zero power returns one
  with derivative zero. The first power has derivative one and powers
  above one have derivative zero. For powers strictly between zero and one,
  the value is zero and a nonzero reverse seed raises `std::domain_error`.
- `atan2(y, x)` returns the angle in radians. The origin is invalid.
  The local derivatives with respect to `y` and `x` are `x/(x*x+y*y)`
  and `-y/(x*x+y*y)`. These formulas also apply by convention on the
  negative x-axis, where the principal angle jumps.
- `hypot(x, y)` returns the Euclidean length. At the origin, both gradient
  components are zero by convention.
- `min(a, b)` and `max(a, b)` send the full incoming derivative to the
  selected argument. A tie selects the left argument, including when it
  is a constant.

- `fma(a, b, c)` rounds the product plus the addend once. The local
  derivatives are `b`, `a` and `1`. All combinations of
  recorded scalars and double constants with at least one active argument
  are supported.

Scalar evaluation uses `std::fma` on MSVC, Linux and MinGW with the
Universal CRT. Some legacy MinGW math libraries round early or overflow
on a finite sum. On x86 and x64 MinGW builds with binary128 support and
the legacy runtime, AdjointForge uses a widened product and corrects
midpoint rounding. The x64 build uses the hardware instruction when
available. Use the default round-to-nearest mode.

Invalid recorded inputs to these operations raise `std::domain_error` during
the forward pass. A singular derivative can fail separately during reverse.

## Windows macros

Define `NOMINMAX` before including Windows headers when practical. If macros
are already present, call `(adjointforge::min)(a, b)` or
`(adjointforge::max)(a, b)` for recorded expressions. Parenthesizing the name
also disables argument-dependent lookup, so import both overload sets in
generic code.

```cpp
#include <adjointforge/adjointforge.hpp>
#include <algorithm>

template<class T>
T cap_value(T value, T limit) {
    using std::min;
    using adjointforge::min;
    return (min)(value, limit);
}
```
