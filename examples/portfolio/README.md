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
   dimensions, applies decoder limits and owns a two-entry cache. One entry
   holds the price and gradient plan from `get`, the other the Hessian-vector
   product (HVP) plan from `getHvp`. Both request JIT compilation and fall
   back to interpretation when needed. Use `Compilation::interpret` for both
   calls if dynamic code is prohibited.
3. Call `makeSession()` once per worker. The sessions share both plans and
   any generated code. Each owns its prepared workspaces and can outlive
   the portfolio. Use each session from only one thread at a time.
4. Preallocate one price per scenario. Inputs, gradients, shocks and products
   each have three columns in row-major order, one for each cash flow and
   one for the continuously compounded annual rate. Use distinct output
   vectors. Rates and rate shocks are decimals, so one basis point is 0.0001.

```cpp
session.evaluate(inputs, prices, gradients);
session.evaluateHvp(inputs, shocks, prices, gradients, products);
```

Choose `evaluate` for prices and gradients alone. `evaluateHvp` returns both
and multiplies each scenario's Hessian by its own shock vector. This product
estimates the change in the gradient for a small shock. For one scenario,
`rateRisk(first, second, rate)` uses the same HVP workspace with a unit rate
direction to return price, rate slope and rate curvature.

The test uses two sessions and checks closed-form prices, gradients, products
and rate curvature across 257 scenarios, including a partial final SIMD group.
