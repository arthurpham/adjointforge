# Compact projection replay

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

## Jacobian-vector products

Both JVP runs return five values and the five changes along the same direction
`(0.5, -0.25, 0.125, -0.0625)` in initial hazard, slope, rate and premium.
The independent check differentiates the integrated survival and discount
formulas and accumulates the directional changes in all daily cash flows.
The compact plan shares the original slot map with value-only replay.
For the 153,316-node projection the two arrays of 11 doubles take 176 bytes
per worker. The shared map takes 153,316 bytes. Ordinary replay uses
2,453,056 bytes per worker. Wider models or conditional logic change these
numbers.

## Checkpointed gradients

The reverse timings compare ordinary and [checkpointed](../docs/checkpoint.md)
reverse replay. Both return all five outputs and the gradient of premium
income minus claims with respect to the initial hazard, slope, discount rate
and premium rate. Before timing, the benchmark checks each component using
the derivatives of integrated survival and discounted daily payments. The
initial hazard and slope derivatives of survival at time t are respectively
`-t × survival` and `-0.5 × t² × survival`.

Compare per-worker scratch and add the shared map once for a checkpoint
plan. The timing includes the recomputation of earlier blocks. Preparation
time is reported separately. The value-only and gradient measurements each
use their own plan. Applications can share one map for all modes using
`CheckpointPlan::valuePlan()`.

## Hessian-vector products

The two HVP timings return the premium surplus, its four gradient entries
and the four entries of the Hessian times the same direction as the JVP
run. The independent reference differentiates the integrated daily gradient
in that direction. Reconstructing both the local values and the tangents
takes extra time. On this model, the default plan uses 60,733 scratch bytes
per worker including output selection bits, plus the shared 153,316-byte
map. Ordinary second-order replay uses 4,906,112 scratch bytes per worker.

## Intermediate output

Two additional tables select the survival probability on day 5,475, output
index 3. Every primal still runs through the final day. Ordinary replay
can stop the directional sweep at the midpoint and start the reverse sweep
there. Checkpoint replay can omit reconstruction after the midpoint. For elapsed years `t`,
the reference differentiates the log probability using
`a = (-t, -0.5 × t², 0, 0)`. The gradient is the survival probability
times `a`. The Hessian-vector product is its directional change times
`a`. The dense Hessian is survival times the outer product of `a` with
itself. All three calculations reuse the workspaces for the full-term surplus.

## Dense matrices

The Jacobian cases compute all five outputs and their 5 × 4 matrix of
first derivatives. The Hessian cases compute the 4 × 4 matrix for premium
surplus, output index 2. The independent reference integrates survival and
its derivatives along each input basis direction. The benchmark checks
every entry before timing and uses the same eight scenarios.

The Jacobian uses the gradient workspace, and the Hessian uses the HVP
workspace. Both reuse caller-allocated matrices. Include those 160 and
128 bytes respectively when budgeting a complete invocation. See the
[API example](../docs/checkpoint.md#dense-matrices) for layout and
failure behavior.

## Parallel replay

Add `-DADJOINTFORGE_BUILD_ACCELERATION=ON` to the configure command to
include persistent worker pools. The parallel table measures the same
eight scenarios with one and four workers, including validation and
synchronization. Pool construction, a warm-up and the checks against the
independent model are outside the timed interval. The smoke run supplies
only two rows, so at most two workers participate.

Run `adjointforge_compact_benchmark --pools` to isolate the worker
pools. This sweep measures values, JVPs, gradients and HVPs for one,
two, three and four workers. Each pool evaluates the same 24 scenarios
on the 30-year graph, giving every worker count an equal division of
rows. Divide the one-worker time per scenario by each parallel time
to get speedup for that operation. Use `--pools --smoke` for one
sample and five scenarios on the one-year graph. The uneven batch
exercises a remainder with each multiworker pool.

`PoolScratchBytes` is the sum of all worker buffers. Add the shared map
once for the whole pool. For example, four HVP workers use 242,932 bytes
of scratch plus 153,316 bytes for the map on the 30-year model.
The pools run scalar rows and do not require JIT support. See the
[parallel guide](../docs/parallel.md#large-graphs) for API details.
