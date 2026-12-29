# Reusing a recorded function

`Recorder::call` takes a finalized `Function` and substitutes arguments
from the current recording. Use it when several models share a calculation
or when one team supplies a [saved graph](serialization.md) to another.
The source can have any number of inputs and outputs, including repeated
outputs. Include `<adjointforge/adjointforge.hpp>` and use C++17.

## Two annual periods

Record one period once. Its inputs are opening balance, rate and fee.
It returns the closing balance and the interest earned. The outer model
uses the first period's balance as the next opening balance. Both periods
share the same variable rate and take a fixed fee of one.

```cpp
#include <adjointforge/adjointforge.hpp>

namespace af = adjointforge;

af::Function period() {
    af::Recorder r;
    const auto balance = r.input(), rate = r.input(), fee = r.input();
    const auto interest = balance * rate;
    return r.finalize({balance + interest - fee, interest});
}

int main() {
    const auto step = period();
    af::Recorder r;
    const auto balance = r.input(), rate = r.input();
    const auto first = r.call(step, {balance, rate, 1.0});
    const auto second = r.call(step, {first[0], rate, 1.0});
    const auto account = r.finalize({second[0], first[1] + second[1]});

    auto w = account.createWorkspace();
    w.setInputs({80, 0.125});
    account.forward(w);
    account.reverse(w, 0);
    return w.value(0) == 99.125 && w.value(1) == 21.125 &&
           w.gradient(0) == 1.265625 && w.gradient(1) == 179 ? 0 : 1;
}
```

## Recording rules

- Supply an initializer list or a `std::vector<Scalar>`. Match all declared
  inputs in order, even unused ones. Use `{}` for a function with no inputs.
  Arguments may be literals, variables, intermediate expressions or the
  same value supplied several times.
- The result is a `std::vector<Scalar>` in the source's output order.
  Passing handles from a different recorder or the wrong argument count
  throws `std::invalid_argument`. If a call fails, the target retains its
  original nodes and callback bindings. Its storage capacity can grow.
- Calling a function records its operations without evaluating them.
  Finalizing the outer function removes unreachable operations and
  recomputes activity. For instance, an input used as a power's exponent
  can become passive when supplied as a constant.
- A source can be an earlier snapshot of the same recorder. Independent
  recorders can also use a single immutable source concurrently. Each
  recorder requires exclusive access during recording.
- Any [custom rules](custom.md) keep their identity and shared ownership.
  The source can go out of scope. To save the result, register each live
  custom rule once with the same [registry](registry.md).

## Storage and execution

A call appends the source's non-input nodes and one constant per literal
argument. A single offset remaps the body. Temporary storage covers the
result handles, the input bindings when literals are present, and the
source's distinct custom rules. It does not need a second array of node
indices for the body. Use [reserveNodes](optimization.md) to reserve
space up front if the number of calls is predictable.

Each call expands the recording. The finished graph has ordinary operations
that work with [compact execution](compact.md), [checkpointing](checkpoint.md)
and [JIT compilation](acceleration.md). A large number of expanded blocks
can still reach the native code limit. For a C++ routine that supplies
its own analytic derivatives and should occupy one node, see
[custom functions](custom.md).

The [preparation benchmark](../benchmarks/preparation.md) compares a direct
loop with repeated calls to a 256-step block.
