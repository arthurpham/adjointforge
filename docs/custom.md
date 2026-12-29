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
own.

Products of local derivatives, directions and weights use ordinary double
arithmetic in a range where scaling cannot be necessary. For example, a
Hessian row combines two products with a compensated sum. When the five
nonzero factors have magnitudes between `2^-250` and `2^250`, even a
residual left by cancellation stays in range after weighting. Outside
this range the implementation can separate mantissas and exponents to
avoid intermediate overflow and underflow. The final derivatives must
still fit in finite doubles. See the [Black option example](../examples/custom_option.hpp)
for a rule with a captured strike.

## Check a rule before integration

The [C++17 example](../examples/check_derivatives.cpp) checks the Black
call at three forwards. It prints each supplied partial, estimates from
two step sizes and a verdict. The [helper](../examples/check_derivatives.hpp)
is example code you can adapt in your own test suite. It works with a
recorded function of one or two inputs and one output.

```sh
cmake -S . -B build -DADJOINTFORGE_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target adjointforge_check_option
./build/adjointforge_check_option
```

With Visual Studio, run `.\build\Release\adjointforge_check_option.exe`.
To test another rule, record it as the only operation. Choose a smooth
point and an absolute bump in each argument's units. With the unary
`model` from the first example, include `"check_derivatives.hpp"` from
the examples directory and use the following in your test.

```cpp
const auto check = derivative_check::inspect(model, {3.0}, {0.01});
const auto dx = check.gradient[0].assess(1e-8, 1e-6);
const auto dxx = check.hessian[0].assess(1e-7, 1e-6);
```

Pass `false` as the fourth argument to check only first derivatives.
The example uses central differences of values alone. For the mixed
partial it evaluates all four corners of a rectangle. It compares both
off-diagonal entries of the row-major Hessian to this estimate.

Set a separate absolute and relative tolerance per partial. The allowed
error is `absolute + relative * abs(half_step_estimate)`.

- `agree` means the supplied derivative and both step checks pass.
- `mismatch` means the two estimates agree within tolerance but the
  supplied derivative differs from the half-step estimate.
- `unresolved` means the estimates differ too much, a calculation overflowed
  or a roundoff estimate exceeds the tolerance. Try other steps, rescale
  the inputs or use a closed-form reference. The example fails on either
  a mismatch or an unresolved estimate.

Bumps must be distinct, finite and inside the domain. Invalid step sizes
and callback errors propagate as exceptions. The roundoff estimate is
a heuristic. A pricing error shared by all evaluations, solver noise,
symmetry at a kink or a branch change can mislead finite differences.
Test the value independently, repeat at several points and check one-sided
behavior separately at boundaries.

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
