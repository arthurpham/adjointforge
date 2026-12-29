# Dense Jacobians

Call `f.jacobian(w, matrix)` after `f.forward(w)` to compute all output
derivatives at one input point. Each row follows the output order passed
to `finalize`. Columns follow the input declaration order. The derivative
of output `i` with respect to input `j` is at `matrix[i * f.inputCount() + j]`.

```cpp
#include <adjointforge/adjointforge.hpp>
#include <iostream>
#include <vector>

int main() {
    adjointforge::Recorder r;
    auto x = r.input();
    auto y = r.input();
    const auto f = r.finalize({x * y, x + 2.0 * y});
    auto w = f.createWorkspace();
    std::vector<double> matrix(f.outputCount() * f.inputCount());

    w.setInputs({3.0, 5.0});
    f.forward(w);
    f.jacobian(w, matrix);
    // Row 0 is [5, 3]. Row 1 is [1, 2].
    std::cout << matrix[1] << " " << w.gradient(1) << '\n'; // 3 2
}
```

Provide a vector sized to exactly `outputCount() * inputCount()` elements.
Check the product for overflow if dimensions come from untrusted input.
An input-free function requires an empty vector. Rows for constant outputs
and columns for unused inputs contain only zeros. Repeated outputs keep
their individual rows.

The method performs one reverse sweep per output. A successful call allocates
no memory, overwrites every entry and leaves the final row in `w.gradient(j)`.
For one row, call `f.reverse(w, i)`. For a weighted sum of rows, call
`f.reverse(w, weights)` to avoid building the full matrix.

For long graphs, [checkpointed matrices](checkpoint.md#dense-matrices)
reuse forward checkpoints across rows and recompute local values to reduce
the per-worker storage.

For a model with many independent or locally connected outputs, use a
[sparse Jacobian](sparse.md) to group rows with disjoint input dependencies.
It returns a compressed row layout and a reusable execution plan.

## Errors and recovery

An incompatible workspace or incorrect vector size raises `std::invalid_argument`.
Missing forward values raise `std::logic_error`. A matrix exceeding vector
capacity raises `std::length_error`. These checks leave the vector unchanged.
If a reverse sweep fails, the method sets **every** entry to a quiet
NaN and rethrows the original exception. Correct the inputs, run forward
again and reuse the same vector and workspace.
