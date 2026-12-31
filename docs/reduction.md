# Summing independent rows

Use `LoopReducer` when a model has common inputs and you need totals over
many scenarios. Record one row. Declare the common inputs first, followed by
the varying inputs. Prepare an [accelerator](acceleration.md) once and link
`AdjointForge::Acceleration`. The reducer shares its plan and native code.
The default is one group, one worker and values only.

## Example

The first input is a shared market level. Each row supplies one multiplier.
The two sums are the positive payoff above 100 and the terminal market level.

```cpp
#include <adjointforge/reduction.hpp>

namespace af = adjointforge;

af::Recorder recorder;
auto spot = recorder.input();
auto shock = recorder.input();
auto level = spot * shock;
auto price = af::select(level > 100.0, level - 100.0, 0.0);
af::Accelerator plan(recorder.finalize({price, level}),
                     af::Backend::automatic, af::Compilation::jit);

af::ReductionOptions options;
options.groups = 2;
options.workers = 2;
options.gradientOutput = 0;
af::LoopReducer reducer(plan, 1, options);
double market = 100.0;
double scenarios[] = {0.5, 1.0, 1.25, 1.5};
double sums[2], delta;
af::ReductionResult result{{sums, 2}, {&delta, 1}};
reducer.reduce(4, {&market, 1}, {scenarios, 4}, result);
// sums = {75, 425}, delta = 2.75
```

The gradient is the sum of the **selected graph output's** derivatives
with respect to the common inputs. Record the desired scalar objective in
the graph, including any weights or branch choices. The example uses a
strict comparison, so the equality case contributes zero delta. Divide
both sums and derivatives by the number of rows for means. To propagate
through a separate market calibration, pass the summed derivatives to
its [weighted reverse sweep](jacobian.md) once.

## Streaming inputs

```cpp
reducer.reduceGenerated(4, {&market, 1},
    [&](std::size_t first, std::size_t count, af::BufferView tile) {
        for (std::size_t j = 0; j < count; ++j)
            tile.data[j] = scenarios[first + j];
    }, result);
```

The generator runs synchronously. Each call writes the varying columns for
`[first, first + count)` in row-major order. A tile has at most
`plan.width()` rows and lasts only until that callback returns. Fill every
element with a finite value. A model with no varying inputs receives an
empty tile. Successful calls visit each row once, including any scalar
retry. A failed call can stop partway through the rows.

Multiple workers can invoke the same generator concurrently. Use the
absolute row index for deterministic samples, for example with a
counter-based random generator. Keep shared inputs read-only and do not
write result buffers from the callback. Calls on one reducer serialize.
Do not reenter it from a callback or destroy it during a call.

## Compact aggregation

When a report includes many statistics per output, record the underlying
observations and a differentiable objective. The following example reuses
the plan and options above. Graph output 0 is the payoff and graph output
1 is the terminal market level.

```cpp
af::Aggregation fields;
const auto levelSum = fields.addSum(1);
const auto levelSquare = fields.addSquare(1);
const auto positive = fields.addPositivePart(1);
const auto cross = fields.addProduct(0, 1);
const auto crossSquare = fields.addSquaredProduct(0, 1);
const auto counts = fields.addCumulativeCounts(1, {75.0, 100.0, 125.0});

af::LoopReducer report(plan, 1, options, fields);
std::vector<double> statistics(report.sumCount());
report.reduce(4, {&market, 1}, {scenarios, 4},
              {{statistics.data(), statistics.size()}, {&delta, 1}});
// statistics = {425, 50625, 425, 10625, 66015625, 1, 2, 3}
// delta = 2.75
```

Each method returns its starting index in the result. The layout is copied
at preparation and may be reused, changed or destroyed afterwards.

| Method | Contribution for each row |
| --- | --- |
| `addSum(i)` | Output i |
| `addPositivePart(i)` | The larger of output i and zero |
| `addSquare(i)` | Output i squared |
| `addProduct(i,j)` | Output i times output j |
| `addSquaredProduct(i,j)` | The square of the product of outputs i and j |
| `addCumulativeCounts(i, thresholds)` | One count for each threshold greater than or equal to output i |

Thresholds must be nonempty, finite and nondecreasing. Repeated thresholds
are allowed and receive identical counts. Divide counts by the number of
rows to obtain an empirical cumulative distribution. Counts are exact
through 2⁵³ rows. A larger call requesting counts throws `std::length_error`.
The reducer locates one bin per observation, then takes a prefix sum per
group. It checks interpolated bin indices against the supplied thresholds
and uses binary search for irregular grids or a missed boundary.

These statistics are computed after the graph sweep. `gradientOutput` always
selects a graph output, even if its sum is omitted. For the sensitivity
of a product or other statistic, record the desired expression as a graph
output and select that output. Counts receive no automatic derivative.
Use [the compact benchmark](../benchmarks/aggregation.md) to compare the
cost of recording every indicator with a small observation graph.

## Buffer sizes

Sizes count contiguous doubles. Let N be the row count, S the number of
shared inputs, V the remaining inputs, M the value of `sumCount()`
and D the value of `gradientCount()`. By default M is the graph output
count in declaration order. D is S when a gradient output is specified
and zero otherwise.

| View | Elements | Layout |
| --- | ---: | --- |
| shared | S | First S graph inputs |
| varying | N × V | One row per scenario, omitted with a generator |
| sums | M | All sums |
| gradients | D | Shared inputs in declaration order |
| groupSums | groups × M or zero | Optional unnormalized sums, group first |
| groupGradients | groups × D or zero | Optional unnormalized gradients, group first |

All destinations must be disjoint from each other and the inputs. The two
read-only inputs may overlap. Shape, alignment, address range, group counts
and output indices are checked. Empty groups and zero rows produce zeros.
Shared inputs must be finite even for zero rows.

## Ordering and failure

Choose a positive group count up to 2³²−1 and between one and that many
workers including the caller. Group g starts at `firstRow(N, g)`, equal to
floor(N × g / groups). The last boundary is N. Each group processes full
SIMD blocks followed by its own scalar tail. The scalar backend processes
one row at a time. SIMD sums add lanes in row order and groups are folded
in increasing order. Holding the inputs, group count, backend, math mode and
floating-point environment fixed keeps the result independent of worker
count. Chunk ownership can vary from call to call. Changing groups can change rounding and the rows using scalar math.

All results are staged. Any exception, including an overflow in a partial
sum or in the final fold, leaves caller-owned destinations unchanged. The
pool waits for all active workers before propagating a worker exception.
The reducer can be reused immediately. For per-row values or all input
gradients use [batch evaluation](batch.md).

## Storage

Workers usually claim whole groups. When a few large SIMD groups would
leave workers idle, the reducer divides each group into 16 consecutive
slices. A worker finishing a slice publishes its partial results and
claims a slice of the least advanced available group. A group can change
workers, but only one worker updates it at a time. The last slice keeps
the original scalar tail and completes any cumulative counts. The same
group buffers hold intermediate sums, so this needs no additional
numerical workspace. On failure, earlier groups finish before the
reducer reports the earliest failing group.

Each chunk broadcasts the shared prefix
when SIMD starts and refreshes it if SIMD resumes after a scalar tail
or retry. These scalar rows [reuse the packed value array](acceleration.md#scalar-tails-and-recovery).
For up to 16 combined sums and gradients, a multi-worker reducer accumulates
each group in a local array and writes its finished result once. This
avoids repeated writes to shared cache lines between adjacent groups. The
transposes used for ordered sums stay in registers. A scalar retry uses
the existing tile. No allocation is needed in a successful prepared
evaluation with nonallocating callbacks.

`workspaceBytes()` reports logical numeric storage in bytes, independent
of N. Each worker needs the matching accelerator workspace plus
S + V × SIMD width doubles. The ordered fold uses (groups + 1) × (M + D)
doubles in total. The count excludes caller buffers, graph, code, shared [reverse map](acceleration.md#packed-reverse-storage),
aggregation descriptors and thresholds,
allocator metadata and thread stacks.

See the [loop benchmark](../benchmarks/reduction.md) for a comparison
against a bounded loop over ordinary batches.
