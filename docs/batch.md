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
