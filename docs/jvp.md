# Jacobian-vector products

Use `f.jvp(w, direction, result)` after a successful `f.forward(w)` to
compute the directional derivative of every output. For inputs moving
as `x + t * direction`, the result gives the first-order rates of change
at `t = 0` without building the dense Jacobian.

```cpp
#include <adjointforge/adjointforge.hpp>
#include <iostream>
#include <vector>

int main() {
    adjointforge::Recorder recorder;
    auto x = recorder.input();
    auto y = recorder.input();
    const auto f = recorder.finalize({x * y, x + 2.0 * y});
    auto w = f.createWorkspace();
    w.setInputs({3.0, 5.0});
    f.forward(w);

    const std::vector<double> direction{2.0, -1.0};
    std::vector<double> result(f.outputCount());
    f.jvp(w, direction, result);
    std::cout << result[0] << " " << result[1] << '\n'; // 7 0
}
```

Provide distinct vectors. The direction has one finite entry per input,
in declaration order. Use an empty direction for a function with no inputs.
Size the result to the number of outputs in `finalize` order. A successful
call overwrites every result entry, allocates no memory and preserves
`w.value(i)`. It invalidates any previous gradient. Reuse the forward values
for another direction or call `f.reverse(w, weights)` to compute the
transpose product with one weight per output.

At a branch boundary, the library uses the branch selected during the forward
pass. Comparisons contribute no derivative, and `min` and `max` select the
first operand at ties. Both arms still need valid forward values.

The result vector stays unchanged on failure. Incorrect lengths, aliasing
and incompatible workspaces raise `std::invalid_argument`. Missing forward
values raise `std::logic_error`. Nonfinite directions and a nonzero tangent
through an active `sqrt(0)` raise `std::domain_error`. A zero tangent through
`sqrt(0)` contributes zero.
