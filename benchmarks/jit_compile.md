# JIT construction time

Build the optional acceleration library and native compiler with C++17.

```sh
cmake -S . -B build-jit -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DADJOINTFORGE_ENABLE_JIT=ON
cmake --build build-jit --config Release --target adjointforge_jit_compile_benchmark
./build-jit/adjointforge_jit_compile_benchmark
```

With Visual Studio, add `-A x64` or `-A Win32` and run
`.\build-jit\Release\adjointforge_jit_compile_benchmark.exe`.
Use `--smoke` for one sample with smaller models except in the budget test.

## Workloads

The arithmetic case repeatedly applies `y = a*y + b` for 8,192 steps. The
mixed case also takes `log1p(y)` every fourth step. This divides the
forward code into short regions with calls to the interpreter in between.
The experiment requests gradient, Jacobian-vector and Hessian-vector
plans separately for each supported SIMD width. Each plan is constructed
from the same finalized function without using a plan cache.

Run `--sizes` to measure individual plan construction on both sides
of the compact storage thresholds. It uses 96, 512 and 2,049 steps
for each model. The first size fits the direct layout. At 512 steps
the gradient plan can map adjoint slots. At 2,049 steps AVX2 and
AVX-512 gradient plans can also reuse forward slots. JVP and HVP
plans use direct addresses at every size. Compare the same sweep and
size across builds. The larger sizes include more arithmetic per call.

The size sweep omits the separate sharing and code budget tests.
`--sizes --smoke` runs one sample at each of the three sizes, keeping
the same correctness checks.

Use `--repeated` to exercise repeated operands in all three sweeps.
After each arithmetic step it records `t = y+y` followed by
`y = t*0.5 + (t-t)`. The addition needs both derivatives. The
subtraction contributes none. The intermediate values stay in range
on this data, so the reference remains the original arithmetic
recurrence. This variant uses 31, 257 and 2,049 steps. Add `--smoke`
for one sample per size.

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
The [peak memory benchmark](peak.md#concurrent-jit-construction) measures
one or four simultaneous cold builds in isolation.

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

## Large graph fallback

The last table requests an SSE2 HVP plan for two graphs with 180,001
nodes each. The benchmark includes this table if a small SSE2 plan can
compile. It uses the full graph length even with `--smoke` to exercise the
16 MiB code budget. Each row reports the median of seven constructions
(one with `--smoke`) without a large-model warm-up.

* `Product` starts with `y = x` and repeats `y *= x`. Even the minimum
  instruction count exceeds the limit, so the plan uses the interpreter
  and reports zero code bytes.
* `Difference` repeats `y = y - y` instead. These differences have no
  reverse contributions. The generated plan fits in the same budget.

The last plan evaluates three rows at one with a unit direction. The test
checks the primal, gradient and Hessian-vector product against the power
rule or exact zero. The timing measures plan construction only.
