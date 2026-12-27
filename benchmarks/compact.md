# Compact value-only replay

Build the header-only benchmark in Release mode.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_compact_benchmark
./build-bench/adjointforge_compact_benchmark
```

For Visual Studio, run `.\build-bench\Release\adjointforge_compact_benchmark.exe`.
Use `--smoke` for one year, two scenarios and one timing sample.

## Model and checks

A 30-year term policy pays a unit death benefit and collects premiums daily
from surviving policyholders. Mortality hazard rises linearly with time.
The graph updates survival and discount factors over 10,950 days and
accumulates both discounted cash flows. Its five outputs are the present
values of premiums and claims, their difference, survival halfway through
the term and survival at maturity. The midpoint result must remain available
while the second half of the graph runs.

Each runner first checks every output against a separate calculation.
For hazard `a + b t`, survival at time `t` in years is
`exp(-a t - b t² / 2)`. The reference differences successive survival
probabilities to obtain daily deaths and discounts each payment directly.

## Interpreting the numbers

Ordinary value-only replay stores one double per node. The compact plan
reuses slots after their last use. The reported slot count is its peak
allocated double capacity. For `W` workers sharing one plan, compare
`W × ordinary scratch` with `mapping bytes + W × compact scratch`.
The first worker count with a strict saving includes the shared map cost.
These are projected logical buffer sizes. They exclude the common graph,
caller buffers, allocator overhead and temporary plan construction memory.

The default timing is the median of seven single-threaded passes over eight
scenarios, expressed in microseconds per scenario. Each pass includes input
loading, replay, output collection and a checksum. The program times plan
construction separately and excludes recording, workspace allocation and
validation. Compare both time and memory since slot lookups add work and
the smaller scratch buffer can improve cache locality.
