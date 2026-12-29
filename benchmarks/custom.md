# User-defined option pricing

The benchmark sums 32 undiscounted Black calls for 257 scenarios. The two
inputs are the forward and total standard deviation. One graph records
the formula using elementary operations. The other records a
[custom binary call](../examples/custom_option.hpp) per strike.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_custom_benchmark
./build-bench/adjointforge_custom_benchmark
```

For Visual Studio, use `.\build-bench\Release\adjointforge_custom_benchmark.exe`.
Add `-DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON`
at configuration to include the automatically selected SIMD backend and
request native arithmetic. Use `--smoke` for a short validation run.

## Checks and timings

The reference calculates prices with the standard library, computes the
standard deviation sensitivity using the density at the second Black
argument and checks Hessian-vector products using a fourth-order central
difference of the gradient. Both graphs run the checks before and after
timing.

Each timing gives the median of seven passes in microseconds per scenario.
It covers loading inputs and directions, computing value, gradient and
Hessian-vector product, and storing outputs. Recording, plan creation,
allocation and reference checks are outside the timed interval.

The example drops from 483 nodes to 67, including 32 calls. Scalar
second-order scratch drops from 15,456 to 2,144 bytes per worker. This
excludes the 32 shared rule objects, their captures and the lookup table.
A larger rule may save more operations. A small rule can cost more than
equivalent vector arithmetic since each lane calls it separately.
