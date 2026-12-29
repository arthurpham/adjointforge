# Embed AdjointForge in a DLL or shared object

This C++17 example adds batch sensitivities to a host library. Its client
includes only [cost.hpp](cost.hpp) and links only `cost_engine`.
The four exported functions use C linkage and host-defined types. This is
an example boundary for a C++ application. It carries no AdjointForge ABI
guarantee. Match the host and client architectures, calling conventions
and struct layouts. Build the host with a
[compatible installation](../../../docs/package-compatibility.md).

## Build and run

[Install the package](../../../docs/installation.md) or extract its ZIP.
From the repository root, replace `/path/to/prefix` with the directory
containing `include` and `lib`. Use a fresh build directory per package.
For Visual Studio, add `-A x64` or `-A Win32` to the configure command.

```sh
cmake -S tests/consumer -B build-consumer -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/prefix
cmake --build build-consumer --config Release --target shared_consumer
ctest --test-dir build-consumer -C Release -R "^shared_consumer$" --no-tests=error --output-on-failure
```

[The implementation](cost.cpp) links the installed acceleration target
privately when it is present. It requests JIT compilation with automatic
backend selection. `cost_uses_jit` reports whether the HVP plan compiled.
With just the core package it uses checkpointed replay. The callback
executes ordinary C++ code in either case.

## Session and buffers

- `cost_create` captures the positive finite coefficient by value and
  prepares a workspace. Destroy every successful handle with `cost_destroy`
  before unloading the library. Use one session per concurrent call.
- `cost_batch` evaluates `amount * (1 + coefficient * volatility²)`.
  Pass one row of two doubles per scenario for the inputs and for the
  direction, in amount and volatility order. Allocate one value, two
  gradient entries and two Hessian-vector product entries per scenario.
  Each buffer carries its total element count in doubles.
- The caller owns all buffers for the duration of the call. Keep outputs
  disjoint from one another and from the inputs and directions. Ensure
  the declared counts fit the actual allocations.
- The wrapper translates exceptions into status codes. Invalid buffer
  dimensions or overlap leave the outputs untouched. If a callback rejects
  negative volatility, results before the failing row remain valid and
  all output entries from that row onward are NaNs. Correct the data
  before retrying. Discard results from any unexpected failure.

[The client test](verify.cpp) checks the derivatives against the analytic
formula, keeps two configurations alive, exercises a partial final SIMD
batch, and retries after a callback failure.
