# Second-order derivatives

Include `<adjointforge/second_order.hpp>` and link the header-only C++17
target `AdjointForge::AdjointForge`. A `SecondOrder` model shares the recorded
function. It can also use an optimized or [deserialized](serialization.md)
function. This interface uses the scalar CPU backend. For multiple scenarios or accelerated dense Hessians use the
[batched HVP interface](hvp.md). To reduce per-worker storage for a long
model, see [checkpointed matrices](checkpoint.md#dense-matrices).

## One direction

To estimate the effect of a specific market move, request a Hessian-vector
product (HVP). The following example discounts a payment due in two years.
The direction increases the annual interest rate by one basis point.

```cpp
#include <adjointforge/second_order.hpp>
#include <vector>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto cash = r.input();
    auto rate = r.input();
    const af::SecondOrder model(r.finalize(cash * exp(-2.0 * rate)));
    auto w = model.createWorkspace();

    const std::vector<double> x{100.0, 0.05}, move{0.0, 0.0001};
    std::vector<double> gradient(2), product(2);
    const double price = model.evaluate(w, x, move, gradient, product);
    const double estimate = price + gradient[1] * move[1]
                                  + 0.5 * move[1] * product[1];

    std::vector<double> hessian(4);
    model.hessian(w, x, hessian);
    // hessian[3] = d²price / d(rate)² = 4 * price
    return estimate < price && hessian[3] == 4.0 * price ? 0 : 1;
}
```

For general moves `v`, the linear contribution is `gradient · v` and the
quadratic correction is `0.5 * v · product`. Use a unit basis direction to
obtain one Hessian column. For example, an option model with spot first
returns gamma in `product[0]` for direction `{1, 0, ...}`. The
[curve benchmark](../benchmarks/second_order.md) checks an entire 30-rate
portfolio against analytic discount-factor sensitivities.

## Cost and buffers

Both calls take an optional final output index, defaulting to zero. For
`n` inputs, supply exactly `n` entries for inputs, direction, gradient and
product. Writable vectors must be distinct from each other and from both
read-only vectors. Inputs and direction can share a vector. Prepare the
buffers once outside the evaluation loop.

- `evaluate` returns the selected value, writes the gradient and computes
  `H v` in work linear in the graph size. It uses analytic local derivatives.
  The implementation differentiates the reverse sweep in the given direction.
  After the full forward pass the derivative sweeps visit only nodes up
  to the selected output. An [intermediate output](../benchmarks/compact.md#intermediate-output)
  can therefore take less time while using the same workspace.
- `hessian` writes `n * n` entries in row-major order. Entry `i * n + j` is
  the derivative of gradient component `i` with respect to input `j`. Values
  and first-order adjoints are computed once and reused for all columns.
  Columns are computed independently and can differ slightly by rounding
  across the diagonal. Check the square against vector capacity before
  allocating the result, especially on 32-bit hosts.
- `workspaceBytes()` counts four doubles per graph node. This excludes the
  graph, caller buffers and allocation overhead. Successful evaluation
  performs no heap allocation. Share the immutable model between threads
  and use one workspace per concurrent evaluation.

## Branches and errors

All graph nodes must have valid forward values. Only the selected output and
its contributing branches need directional derivatives. At a tie, min and
max follow the first argument. A select differentiates the chosen branch
with the comparison fixed. At zero, abs and the norm at the origin use
zero first and second derivatives by convention. These conventions describe
the selected calculation. A mathematical Hessian can be undefined at a kink.
In particular, differentiating a pathwise option payoff twice can miss
the effect of paths crossing the strike.

A contributing square root at zero can be singular. A power at zero with
fixed exponent strictly between one and two has a singular second derivative.
As in first-order replay, overflow or underflow of intermediate values,
tangents and adjoints can limit the result. Rescale models with extreme
intermediate ranges.

Preflight errors leave destinations untouched. Incompatible scratch space,
aliases or sizes raise `std::invalid_argument`, an invalid output raises
`std::out_of_range` and excessive matrix size raises `std::length_error`.
Inputs and directions must be finite. A numerical failure during the sweeps
fills all requested result vectors with quiet NaNs and rethrows the
exception. The same workspace can be reused.
