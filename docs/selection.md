# Conditions that change during replay

Use `adjointforge::select(condition, when_true, when_false)` when the selected
value depends on the inputs. For example, one recorded option payoff can
handle scenarios on either side of the strike.

```cpp
#include <adjointforge/adjointforge.hpp>

template<class T>
T payoff(T spot, T strike) {
    return adjointforge::select(spot > strike, spot - strike, 0.0);
}
```

With `double` arguments the comparison returns a boolean. With an active
operand, `>`, `>=`, `<`, `<=`, `==` and `!=` produce an `adjointforge::Predicate`
that is evaluated on each forward pass. It cannot be used directly in
`if` or `?:`. Either comparison operand and either branch can be a `double`.
All active arguments must belong to one recorder.

Reverse propagation follows only the selected branch. The condition itself
contributes no derivative. At equality the comparison determines the result,
including when comparing `-0.0` with `+0.0`. The example above chooses zero
at the strike and returns zero sensitivities. Changing `>` to `>=` would give
sensitivities of +1 for spot and −1 for strike there. This is a branch
convention at a kink where the ordinary derivative does not exist.

**Both branches run during the forward pass.** For example,
`select(x > 0.0, sqrt(x), 0.0)` raises `std::domain_error` at negative
`x`. At zero, the square root has a valid value and receives no adjoint,
so evaluation returns zero with zero derivative. To accept negative inputs
too, choose a valid argument before taking the square root.

```cpp
auto positive = x > 0.0;
auto safe = adjointforge::select(positive, x, 1.0);
auto result = adjointforge::select(positive, adjointforge::sqrt(safe), 0.0);
```
