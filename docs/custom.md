# User-defined differentiable functions

Use `CustomUnary` or `CustomBinary` to call a C++ routine that already
provides derivatives. A recorded call occupies one operation in the graph.
The library composes the local derivatives with the rest of the model.
Both wrappers are available on the header-only C++17 target.

For a routine already recorded as a `Function`, use
[`Recorder::call`](composition.md) to substitute arguments and reuse
all its outputs. It supports any input count and uses the derivatives
of the recorded operations.

## A unary rule

The three callbacks below return the value, first derivative and second
derivative. Calls with a `double` evaluate immediately. Calls with a recorded
`Scalar` create an operation whose callbacks run at replay time.

```cpp
#include <adjointforge/custom.hpp>
#include <adjointforge/second_order.hpp>

int main() {
    namespace af = adjointforge;
    const double scale = 2.0;
    const af::CustomUnary fee(
        [scale](double x) { return scale*x*x; },
        [scale](double x) { return 2*scale*x; },
        [scale](double)   { return 2*scale; });

    af::Recorder recorder;
    const auto x = recorder.input();
    const auto model = recorder.finalize(fee(x) + x);
    const af::SecondOrder risk(model);
    auto w = risk.createWorkspace();
    std::vector<double> gradient(1), product(1);
    const double value = risk.evaluate(w, {3}, {5}, gradient, product);
    return value == 21 && gradient[0] == 13 && product[0] == 20 ? 0 : 1;
}
```

## Two arguments

For `CustomBinary`, return the partial derivatives in argument order.
The symmetric Hessian stores the mixed partial once. The library uses
it for both off-diagonal entries.

```cpp
using Rule = adjointforge::CustomBinary;
const Rule cost(
    [](double x, double y) { return x*x + 3*x*y + 4*y*y; },
    [](double x, double y) { return Rule::Gradient{2*x+3*y, 3*x+8*y}; },
    [](double, double)     { return Rule::Hessian{2, 3, 8}; });
```

The gradient fields are `dx, dy`. The Hessian fields are `dxx, dxy, dyy`.
Either argument can be a passive number. Supplying the same variable twice
combines both partials. For example, `cost(x,x)` has derivative `16*x` and
second derivative `16`. The library combines `dxx + 2*dxy + dyy` with
compensated addition and applies the direction and incoming weight using
scaled products. Callbacks still need to supply finite partials of their
own. See the [Black option example](../examples/custom_option.hpp)
for a rule with a captured strike.

## Callback contract

- Value and first derivative callbacks are mandatory. The final callback
  is optional for first-order calculations. A second-order sweep that needs
  a missing Hessian throws `std::logic_error`. Supply an explicit zero
  Hessian for a linear function.
- Return finite values and partials for every evaluated point. Use
  `std::domain_error` for invalid model inputs. The library rejects NaNs and
  infinities. Both arms of a recorded selection must have valid values.
  A zero reverse seed can bypass an unused derivative.
- Write deterministic callbacks without side effects. Optimization,
  checkpoint reconstruction, sparse sweeps and packed retry can change the
  number and order of calls. Packed execution can attempt a derivative on
  an unused path. If it throws, scalar replay determines whether that path
  contributes, and preserves the original exception on a failing row.
- Capture configuration by value or use shared ownership of immutable
  state. The recorder and its snapshots keep the callbacks alive. A snapshot
  retains only rules reachable from the selected outputs. Avoid capturing
  a handle to the same recording, which can create an ownership cycle.
  Keep the module containing the callback code loaded while any plan or
  workspace can still use it.
- A single rule may run on several workers at once. The caller is responsible
  for thread safety and any memory allocation inside a callback. Prepared
  replay reuses its own buffers.

## Execution and storage

All paths use the supplied derivatives, including Jacobians, weighted
reverse sweeps, JVPs, Hessians, compact replay and checkpointing. Sparse
analysis conservatively includes both active arguments. In the compiled
extension each custom call runs one lane at a time. Supported arithmetic on
either side remains eligible for SIMD and JIT compilation. The compiler
never embeds callback addresses in generated code.

Copies of a wrapper retain the same rule identity. `optimize` can merge
calls with the same rule and the same ordered arguments. Separately
constructed rules stay distinct even if their callback types match.
Constant calls can fold into ordinary literals.

`Function::customFunctionCount()` returns the number of distinct retained
rules. Shared callback objects, captured data and registry storage are
separate from reported workspace bytes. Version 1 archives cannot represent
live callbacks. Plain `serialize` throws `std::invalid_argument` when this
count is nonzero. Use [CustomRegistry](registry.md) to record stable rule
IDs in version 2 files and supply the matching callbacks on each host.
The [call strip benchmark](../benchmarks/custom.md) compares a custom rule
with a model built from elementary operations.
