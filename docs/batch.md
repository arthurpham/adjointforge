# Evaluate a batch of scenarios

Include `<adjointforge/batch.hpp>` to replay the same function on a series of
input rows. Each call computes all output values. Pass a gradient buffer to
also compute the derivatives of one selected output with respect to every
input. Both modes reuse one prepared workspace and allocate no memory on
success.

```cpp
#include <adjointforge/batch.hpp>
#include <iostream>
#include <vector>

int main() {
    adjointforge::Recorder r;
    auto cash = r.input();
    auto rate = r.input();
    auto pv = cash * exp(-2.0 * rate);
    const auto f = r.finalize({pv, cash - pv});
    auto w = f.createWorkspace();

    constexpr std::size_t rows = 2;
    const std::vector<double> inputs{100.0, 0.05, 200.0, 0.01};
    std::vector<double> values(rows * f.outputCount());
    std::vector<double> gradients(rows * f.inputCount());
    adjointforge::evaluateBatch(f, w, inputs, rows, values, &gradients, 1);
    for (std::size_t i = 0; i < rows; ++i) {
        std::cout << values[i * f.outputCount()] << " "            // present value
                  << gradients[i * f.inputCount() + 1] << '\n';    // d(cash - pv)/d(rate)
    }

    // Omit both optional arguments for values alone.
    adjointforge::evaluateBatch(f, w, inputs, rows, values);
}
```

All buffers use row-major order. Within a row, inputs and derivatives follow
input declaration order. Values follow the output list passed to `finalize`.
The optional output index defaults to zero. The gradient buffer contains one
Jacobian row per scenario. The helper does not resize any vector.

## Validation and failures

Use distinct vectors with exactly the sizes shown above. Check untrusted
dimensions before multiplying sizes in caller code. The helper rejects
dimensions exceeding vector capacity with `std::length_error`, aliased or
incorrectly sized buffers or an incompatible workspace with `std::invalid_argument` and an invalid output
index with `std::out_of_range`. These checks precede any writes. Zero rows
require empty buffers and leave the workspace untouched.

Rows run in order. If a workspace or numerical operation throws, completed
rows remain valid. The helper fills every output and requested derivative
from the failing row to the end with quiet NaNs and rethrows the original
exception. Discard that suffix or correct the inputs and replay the batch.
On successful nonempty calls the workspace contains the final row.

The helper starts no threads. To process independent batches in parallel,
share the immutable function and give each worker its own workspace and
output buffers.

## Portfolio gradients with one reverse sweep per row

When a model returns several prices, pass their positions as output weights
(seeds) to obtain the gradient of the weighted sum. For each row the result
is the vector–Jacobian product `seedsᵀ J`. Positions are held constant and
can differ across scenarios. This avoids forming the entire Jacobian.

```cpp
#include <adjointforge/batch.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input();
    auto f = r.finalize({x * x, x + 1.0});
    auto workspace = f.createWorkspace();
    std::vector<double> inputs{3.0, 4.0};
    std::vector<double> weights{2.0, -1.0, 0.5, 3.0};
    std::vector<double> values(4), gradients(2);
    af::evaluateBatchVjp(f, workspace, inputs, 2, values, weights, gradients);
    return gradients[0] == 11.0 && gradients[1] == 7.0 ? 0 : 1;
}
```

All buffers are row-major. Use `rows * f.outputCount()` elements for both
weights and values, and `rows * f.inputCount()` for inputs and gradients.
Values still contain all individual prices. The first example row returns
9 and 4, with combined derivative `2 * (2 * 3) - 1 = 11`. Duplicate outputs
accumulate weights in output order. Zero weights can suppress singular
derivatives, but every forward value must be valid.

With the [compiled extension](acceleration.md), the two equivalent calls are

```cpp
model.evaluateVjp(scratch, inputs, rows, values, weights, gradients);
pool.evaluateVjp(inputs, rows, values, weights, gradients);
```

Use a derivative-capable workspace or [worker pool](parallel.md). Weights
and inputs are read-only and may share storage. Neither destination may
alias any other buffer. Shape and alias errors leave destinations untouched.
Nonfinite weights and overflowing accumulated weights use the same failed-row
and NaN suffix rules as other numerical errors. Differentiate a product
inside the recorded model if the weights themselves depend on the inputs.

See the [portfolio benchmark](../benchmarks/portfolio.md) for a 12-bond
example with an independent check of each sensitivity.
