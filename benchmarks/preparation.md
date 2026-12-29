# Preparing a large graph

Build the standalone C++17 benchmark with the header-only library.

```sh
cmake -S . -B build-bench -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --config Release --target adjointforge_preparation_benchmark
./build-bench/adjointforge_preparation_benchmark
```

With Visual Studio, run `.\build-bench\Release\adjointforge_preparation_benchmark.exe`.
The accelerated suite also runs this executable. Use `--smoke` for one
pass with 8,192 steps and a check on allocation sizes.

## Workload

Start with `y = x` and add `x * (0.5 * 2.0)` 262,144 times using
recorded constants. Declare a second, unused input after the final step.
Each row reports one preparation operation.

| Row | Operation |
| --- | --- |
| Record | Record with the default container growth policy |
| Reserved | Record the same model with one call to `reserveNodes` before the first input |
| Composed | Reserve and call a [recorded 256-step block](../docs/composition.md) for the same recurrence |
| Snapshot | Finalize the running value, a passive negative zero and the same running value again |
| Prefix | Select the initial input twice with a passive negative zero between them |
| Schedule | Assign live slots for compact replay and verify a Jacobian-vector product |
| Save | Serialize the full snapshot to a v1 byte vector and compare it with a reference archive |
| SaveInto | Write the same bytes to an existing buffer with no further allocation |
| Load | Decode and validate the full snapshot from a v1 byte vector |
| Optimize | Fold the scale to one and reuse the common product |
| Unique | Optimize a chain of 262,144 additions of one input with no common expressions |
| Constants | Fold 262,144 additions of a recorded one and multiply the resulting scale by the input |

For each replay the benchmark checks the node count, input and output order,
sign of zero, values and gradient. The first output has derivative
262,145 with respect to the first input, or one for the prefix.
Both derivatives with respect to the unused input are zero.

## Recording transfer

The second table measures [finalizeAndReset](../docs/optimization.md#transfer-a-recording)
for the same 524,294-node result as `Snapshot`. Both variants record the
256-step blocks into a fresh buffer with room for the passive output.
Recording and reservation occur before each timed transfer. `Ordered`
declares both inputs up front. `Interleaved` declares the unused input at
the end, which requires moving it to the front of the finished function.
The smoke test checks that ordered transfer uses only bookkeeping storage,
while interleaved transfer has space for one extra 32-bit slot per node.
The original recording storage is already live at the start of the
measurement. The returned function takes ownership of that allocation.

## Sparse planning

The last table times construction of a [sparse Jacobian](../docs/sparse.md)
for eight balances observed at equal intervals. At each step the balance
increases by the opening balance times a fixed rate. Both inputs affect
every row. `Complete` declares only these two inputs and `Unused` adds a
third input that appears in no row. Both plans must contain 16 entries
and use eight reverse sweeps. The benchmark checks the pattern, values
and analytic derivatives after each measurement. The smoke test allows
two bytes per node for dependencies plus 16 KiB for the small returned
plan, coloring data and bookkeeping. Wider models can also need a stack.

## Measurements

Time is the median of seven passes, in microseconds for sparse planning
and milliseconds for all other tables. Recording time
includes creating the recorder and any reservation. The composed case
uses an existing block. The smoke test compares its serialized result
byte for byte with the directly recorded graph. The remaining rows
start with an existing recording, snapshot or archive. Replay checks
and destruction of the result are outside the timed interval. The
524,293-node recording just exceeds a power of two. The default growth
cost varies with the C++ standard library and the final node count.

The executable replaces ordinary C++ allocation functions
to track requested bytes. The counter updates are included in the timings.
The benchmark reports the largest additional live allocation total across
the passes, including the returned function. It excludes storage live
before the operation (including the destination of `SaveInto`), tracking
headers, allocator overhead, alignment padding, thread stacks and over-aligned allocations. The graph uses
default-aligned storage. Process memory can be higher.

The smoke test checks that a full snapshot fits the compact node array
plus one 32-bit slot per source node, that selecting the first input uses
bounded space, that scheduling fits one byte per node, that saving fits
one archive and that loading fits one node array. For the three
optimization workloads, the checks allow 17, 29 and 19 bytes per source
node respectively. Each check allows another 16 KiB for handles, pages,
small output arrays and runtime bookkeeping.
There is no timing threshold.
