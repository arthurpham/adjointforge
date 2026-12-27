# Optional batch acceleration

Use this extension when the same function processes many independent scenarios.
The original header-only API remains available without compiled dependencies.

```sh
cmake -S . -B build-fast -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-fast --config Release
ctest --test-dir build-fast -C Release --output-on-failure
cmake --install build-fast --config Release --prefix "<prefix>"
```

With Visual Studio 2022 use a fresh build directory per target and pass
`-A Win32` or `-A x64`. Link the static library built for your architecture,
compiler and runtime. The compiled ZIP includes that library alongside the
headers. Prefer separate installation prefixes for different variants.
If embedding with `add_subdirectory`, enable the build option before adding
the project. The installed package supports the same target.

```cmake
find_package(AdjointForge CONFIG REQUIRED)
target_link_libraries(pricing PRIVATE AdjointForge::Acceleration)
```

## Prepare once per model

```cpp
#include <adjointforge/acceleration.hpp>
#include <iostream>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input();
    const af::Accelerator model(r.finalize(x * x + 1.0));
    auto scratch = model.createWorkspace();
    std::vector<double> inputs{1,2,3,4,5,6,7,8,9};
    std::vector<double> values(inputs.size()), gradients(inputs.size());
    model.evaluate(scratch, inputs, inputs.size(), values, &gradients);
    std::cout << af::backendName(model.backend()) << " " << model.width()
              << " " << values.back() << " " << gradients.back() << '\n';
}
```

The last scenario returns 82 and derivative 18. The layout, output selection
and error behavior follow [evaluateBatch](batch.md). Omit the gradient buffer
for a value-only call. Share the immutable accelerator between workers. Each
worker needs its own scratch object from that accelerator or a copy of it.
Successful calls reuse prepared storage. The scalar workspace and two packed
buffers use about `16 * (1 + width) * nodeCount()` bytes for SIMD. Budget for
all workers, particularly in 32-bit processes.

## Choosing the instruction set

By default the extension selects the widest supported backend among AVX-512
(eight doubles), AVX2 (four), SSE2 (two) and scalar. It checks the compiled
variants, CPU features and OS register support at runtime. To pin a target
pass, for example, `af::Backend::avx2` as the second constructor argument.
An unavailable explicit target resolves to scalar. Query `af::isAvailable`
or inspect the resolved backend. Configure with `-DADJOINTFORGE_ENABLE_SIMD=OFF`
for a scalar-only build of the extension. Avoid global architecture flags such
as `-march=native` on a build intended for older processors.

Each lane holds one scenario. Arithmetic, comparisons, selection and square
root have packed implementations. Transcendentals, fused operations and
range-sensitive derivatives can use scalar math in each lane. Incomplete
vectors use scalar replay. On a numerical error, the first unpublished block
is retried in scalar order to identify the failing row. Both branches of a
selection must have valid forward values.

The widest backend can lose to a narrower one on some CPUs or small batches.
Use the [benchmark](../benchmarks/acceleration.md) with representative data.
