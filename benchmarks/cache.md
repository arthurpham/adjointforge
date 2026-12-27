# First-order and HVP plan preparation

Build the cache benchmark in Release mode.

```sh
cmake -S . -B build-cache -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON
cmake --build build-cache --config Release --target adjointforge_cache_benchmark
./build-cache/adjointforge_cache_benchmark
```

With a Visual Studio generator, run `.\build-cache\Release\adjointforge_cache_benchmark.exe`.
Use `--smoke` for a short validation run.

## What the timings include

The benchmark records one polynomial and requests automatic CPU selection
and JIT compilation for both an `Accelerator` and an `HvpAccelerator`.
It reports each plan's backend and generated code size. If native code is
unavailable, the benchmark measures preparation and reuse of interpreted
plans. An HVP plan can also use native first-order sweeps alone.

Each result is the median of seven single-threaded samples, in nanoseconds
per operation. Each sample measures one of the following loops.

- **Fresh preparation** constructs and destroys 100 plans directly. This
  includes native code generation and release when available. It excludes
  cache lookup and insertion.
- **Cache hits** retrieve and release 50,000 handles using `get` or `getHvp`.
  Both entries share the same [LRU and code budget](../docs/cache.md).
  The requested entry is already first in the list for each timed loop.

Both loops accumulate the code size and lane count in a 64-bit checksum.
Recording, workspace creation, evaluation and validation are outside the
timed intervals. The smoke run uses one construction and ten hits per
sample. Use the full run for timing comparisons.

## Validation

The polynomial is `x^97 + 1 + x + ... + x^95`. At `x = 1` its value is
97, its derivative is 4,657 and its second derivative is 295,072. Each
cache hit used for validation reuses the workspace created from the first
handle of that kind. Across 33 rows the benchmark checks the values and
gradients of both plans and the Hessian-vector product for directions
from −2 through 2 in steps of 1/8.

The final counters must show two resident entries, two misses, one hit per
validation and timed lookup, no evictions, and the sum of both plans'
code sizes. The timings cover repeated access to the most recently used
entry. Lock contention, longer list searches and eviction costs require
a different workload.
