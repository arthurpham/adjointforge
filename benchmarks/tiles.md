# Wide portfolio benchmark

Build a Release configuration with `ADJOINTFORGE_BUILD_ACCELERATION=ON`,
`ADJOINTFORGE_ENABLE_JIT=ON` and `ADJOINTFORGE_BUILD_BENCHMARKS=ON`.
Run the `adjointforge_wide_benchmark` target's executable. Pass `--smoke`
for one sample of 131 scenarios. Unsupported backends and unavailable JIT
compilation are reported as skipped.

Each row contains 64 pairs of signed quantities and price changes. Its 129
outputs are total profit and loss followed by the same 64 trade contributions
in reverse and original order for two reports. This tests wide row packing,
repeated output indices and a partial final SIMD group with little arithmetic.
For each runner and mode a warm-up checks every value and, when requested,
all 128 derivatives of the total. The reference multiplies quantities by
changes and swaps each input pair to get the gradient. Integer quantities
and binary ticks keep these checks exact.

The default run reports the median of seven single-threaded batches of
4,099 rows, in nanoseconds per row and millions of rows per second
(1,000 divided by nanoseconds per row). Each timed call includes reading
inputs and writing all values, optionally with one reverse sweep per scenario.
Compilation, workspace creation, validation against the reference and the
sampled checksum are outside the timer.
