# A C++17 pricing library

This example wraps a two-payment model behind a public C++ header that uses
only the standard library. The implementation uses AdjointForge privately.
Build it independently with an installed acceleration package.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=<absolute package prefix>"
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

With Visual Studio, add `-A Win32` or `-A x64` to the configure command.
The library and caller must target the same architecture and use compatible
C++ runtimes. The example is also built in the main project when both
`ADJOINTFORGE_BUILD_EXAMPLES` and `ADJOINTFORGE_BUILD_ACCELERATION` are on.

1. `recordPortfolio()` records a model with two cash flows and one shared
   annual rate. Save these bytes in your model store. They contain no
   executable code. Authenticate external models before decoding and keep
   a separate schema for input order, units and model identity.
2. Create a `Portfolio` from the saved model once per version. It checks
   dimensions, applies decoder limits and owns a bounded plan cache.
3. Call `makeSession()` once per worker. Each session has its own prepared
   buffers and a handle to the shared plan. It can outlive the portfolio.
   Use each session from only one thread at a time.
4. Preallocate the input, price and gradient vectors for each batch.
   Both inputs and gradients use three consecutive entries per scenario.
   The example requests JIT compilation and also runs with the interpreter
   if executable memory is unavailable. Use `Compilation::interpret` when
   dynamic code is prohibited.
5. For a selected scenario, `rateRisk` computes the first and second rate
   derivatives using the scalar second-order API. A unit rate direction
   gives the rate column of the Hessian without constructing a matrix.

The test checks 257 scenarios against closed-form values, gradients and
curvature, including a partial final SIMD group.
