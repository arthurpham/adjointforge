# Loop reduction benchmark

The [projection](reduction.cpp) evaluates 32,768 scenarios at 16 dates.
Each mark is a degree-five polynomial of one scenario input, with six
shared coefficients per date. The result contains each mark's sum,
the sum of positive marks over dates and scenarios, and all 96
sensitivities of that positive total to the coefficients. A direct
power-series calculation independently checks every entry on every run.
The model uses Horner evaluation and a strict positive test. Binary
fractions keep the reference and the accumulated derivatives exact.

```sh
cmake -S . -B perf -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON
cmake --build perf --config Release --target adjointforge_reduction_benchmark
./perf/adjointforge_reduction_benchmark
```

For Visual Studio, configure with `-A Win32` or `-A x64` in separate build
directories and run `.\perf\Release\adjointforge_reduction_benchmark.exe`.
Use `--smoke` for one short check with 515 rows and uneven groups.

All methods use the same accelerator, deterministic samples and eight
ordered groups. The runtime selects the backend and reports whether JIT
compilation succeeded.

| Method | Evaluation |
| --- | --- |
| Tiled | One worker fills batches of 32 rows, including shared inputs, evaluates every row and folds the values and gradients in caller code. |
| Reduced | One worker generates only varying inputs and uses [LoopReducer](../docs/reduction.md). |
| Reduced4 | The same reducer runs with four workers, including the caller. |

The median covers seven timed runs after one warm-up, rotating the order
of methods. Each measurement includes sample generation and the final
fold. Setup, independent verification and printing are outside the timer.
`Workspace_bytes` counts logical scratch, including temporary input and
result buffers, and excludes the common coefficients, returned arrays,
graph, executable code, allocator overhead and thread stacks. The tiled
baseline also uses bounded memory and reuses a single partial result.
Use an idle host when comparing timings.
