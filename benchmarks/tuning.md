# Measured backend selection

Configure an optimized build with the optional native compiler.

```sh
cmake -S . -B build-tune -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON
cmake --build build-tune --config Release --target adjointforge_tuning_benchmark
./build-tune/adjointforge_tuning_benchmark
```

With Visual Studio, use `-A Win32` or `-A x64` when configuring and run
`.\build-tune\Release\adjointforge_tuning_benchmark.exe`. Use `--smoke` for
19 rows. The normal run uses 1,027. Both sizes exercise scalar tails.

A 17-year bond pays 3 annually and repays 100 at maturity. Each payment
has an independent continuously compounded zero rate. The benchmark
[tunes](../docs/tuning.md) six operations on this graph. It lists each
eligible backend and execution mode, its logical workspace and native
code sizes, median nanoseconds per row and the selected plan. In the
dense case one row means a complete 17-by-17 Hessian.

Total tuning time includes plan preparation, measurement and validation.
Reported per-row times cover prepared calls. Each median uses seven
samples. Short calls repeat within a sample to reduce timer overhead.
A winner can differ across operations, hardware or runs. Pin a CPU and
repeat under representative load before choosing a deployment policy.

After selection, the benchmark shifts all rates up by ten basis points
and checks every returned result on this separate data. Payment value
`P` at year `t` contributes `-t P` to its own rate gradient and `t² P` to
its diagonal Hessian entry. All cross terms vanish. Per-row output
weights scale the gradient. Alternating one-basis-point rate shocks
give the price move through the gradient dot product and scale the
corresponding diagonal terms in the Hessian-vector product.
