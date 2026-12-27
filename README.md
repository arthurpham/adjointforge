# AdjointForge

AdjointForge is a header-only C++17 library for reverse-mode automatic differentiation.
Record a scalar expression once, then evaluate its value and gradient at different inputs.

## Discount a cash flow

```cpp
#include <adjointforge/adjointforge.hpp>
#include <iostream>

int main() {
    adjointforge::Tape tape;
    auto cash = tape.input();
    auto rate = tape.input();
    auto years = tape.constant(2.0);
    auto pv = cash * (tape.constant(0.0) - rate * years).exp();

    auto result = tape.evaluate(pv, {100.0, 0.05});
    std::cout << result.value << " " << result.gradient[1] << '\n';
}
```

This prints approximately `90.4837 -180.967`. The second number is the derivative
with respect to the annual rate expressed as a decimal. Inputs and gradients
follow the order of calls to `input()`. Keep the tape alive while using its variables.

Use `include/` on your compiler's include path or add this directory with
CMake's `add_subdirectory` and link the `adjointforge` interface target.

## Build and test

Use CMake 3.20 or newer for the commands below. Choose one configuration.

| Target | Configure |
| --- | --- |
| Windows x86 | `cmake -S . -B build -G "Visual Studio 17 2022" -A Win32 -DEXPECTED_BITS=32` |
| Windows x64 | `cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DEXPECTED_BITS=64` |
| Linux x86-64 | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DEXPECTED_BITS=64` |

Use separate build directories when switching architectures.

```sh
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

GitHub Actions runs all three configurations. The Windows x86 job runs a 32-bit
executable on a 64-bit Windows host.

## Scope

The initial interpreter supports double-precision addition, subtraction,
multiplication, division, exponential and natural logarithm. Supply finite inputs
and keep intermediate values and derivatives in range. Use positive logarithm
arguments and nonzero divisors. Domain errors are unchecked.

Evaluation allocates two arrays of doubles for intermediate values and adjoints.
Large graphs can exhaust a 32-bit process's address space. There is no JIT or
explicit SIMD backend in this version.
