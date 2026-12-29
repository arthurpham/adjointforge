# JIT construction time

Build the optional acceleration library and native compiler with C++17.

```sh
cmake -S . -B build-jit -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DADJOINTFORGE_ENABLE_JIT=ON
cmake --build build-jit --config Release --target adjointforge_jit_compile_benchmark
./build-jit/adjointforge_jit_compile_benchmark
```

With Visual Studio, add `-A x64` or `-A Win32` and run
`.\build-jit\Release\adjointforge_jit_compile_benchmark.exe`.
Use `--smoke` for one sample on a smaller graph.

## Workloads

The arithmetic case repeatedly applies `y = a*y + b` for 8,192 steps. The
mixed case also takes `log1p(y)` every fourth step. This divides the
forward code into short regions with calls to the interpreter in between.
The experiment requests gradient, Jacobian-vector and Hessian-vector
plans separately for each supported SIMD width. Each plan is constructed
from the same finalized function without using a plan cache.

The reference propagates all three input partials and their directional
derivatives directly through the recurrence. The benchmark checks the
warm-up and last measured plans on nine scenarios, covering a full SIMD
group and a scalar tail. Every measured plan must produce the same code
size. If native compilation is unavailable the benchmark reports that
case as skipped. Configure with `-DADJOINTFORGE_REQUIRE_JIT_TEST=ON` to
require native compilation on a supported test machine.

## Reading the results

`MedianUs` is the median of seven fresh plan constructions after warm-up.
It includes encoding, allocation and the change to read/execute page
permissions. It excludes recording, workspace creation, evaluation,
correctness checks and plan destruction. `NsPerNode` divides by the full
graph size. `CodeBytes` includes alignment and excludes page rounding.

Compare the same workload, SIMD backend and sweep on the same host with
the same toolchain. Compiler options, virtual memory policies and CPU load
can all influence setup time. For repeated evaluation of the same model,
reuse a prepared plan or measure the [plan cache](cache.md).

## Sharing one plan

The second table prepares all three operations together. `SeparateUs`
measures construction of three independent plans. `SharedUs` measures
construction of an HVP plan and its [two handles](../docs/hvp.md#reuse-the-compiled-sweeps).
Both columns are medians, with the measurement order alternating between
samples. The same numerical checks run on the warm-up and final sample.

`SeparateBytes` sums the three code sizes. `SharedBytes` counts the full
HVP plan once. These numbers exclude the workspaces, which each operation
still needs for evaluation. This comparison applies when an application
uses all three operations on the same model.
