# Optional batch acceleration

Use this extension when the same function processes many independent scenarios.
The original header-only API remains available without compiled dependencies.

```sh
cmake -S . -B build-fast -DADJOINTFORGE_BUILD_ACCELERATION=ON -DADJOINTFORGE_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-fast --config Release
ctest --test-dir build-fast -C Release --output-on-failure
cmake --install build-fast --config Release --prefix "<prefix>"
```

With Visual Studio 2022 use a fresh build directory per target and pass
`-A Win32` or `-A x64`. Link the static library built for your architecture,
compiler and runtime. The compiled ZIP includes that library alongside the
headers. Prefer separate installation prefixes for different variants.
If embedding with `add_subdirectory`, enable the build option before adding
the project. The installed package supports the same target.

```cmake
find_package(AdjointForge CONFIG REQUIRED COMPONENTS Acceleration)
target_link_libraries(pricing PRIVATE AdjointForge::Acceleration)
```

## Prepare once per model

```cpp
#include <adjointforge/acceleration.hpp>
#include <iostream>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input();
    const af::Accelerator model(r.finalize(x * x + 1.0));
    auto scratch = model.createWorkspace();
    std::vector<double> inputs{1,2,3,4,5,6,7,8,9};
    std::vector<double> values(inputs.size()), gradients(inputs.size());
    model.evaluate(scratch, inputs, inputs.size(), values, &gradients);
    std::cout << af::backendName(model.backend()) << " " << model.width()
              << " " << values.back() << " " << gradients.back() << '\n';
}
```

The last scenario returns 82 and derivative 18. The layout, output selection
and error behavior follow [evaluateBatch](batch.md). Omit the gradient buffer
for a value-only call. Share the immutable accelerator between workers. Each
worker needs its own scratch object from that accelerator or a copy of it.
The [parallel evaluator](parallel.md) manages these workspaces for you.
Successful calls reuse prepared storage. Allocation happens during
workspace creation. The executing thread [first touches](parallel.md#choosing-a-worker-count)
numeric storage as needed, including native constants on the first
full SIMD block.

## Packed reverse storage

An ordinary first-order SIMD plan can reuse adjoint storage after a
node has passed its contribution to its parents. All output seeds start
live together, including repeated outputs in a VJP. Inputs have fixed
slots, so returned gradients stay in declaration order. The interpreter
and generated code share the schedule. A guarded block can still switch
to checked reverse rules or retry individual rows.

On compact AVX2 and AVX-512 plans with at least 128 inputs, the first
pullback that contributes to an input can start its sum from positive
zero. The plan records the longest contiguous run of these inputs so
each block can skip clearing that range in advance. Directly seeded and
unused inputs still start with an explicit clear. Input order, per-worker
storage and the size of the shared slot maps stay the same.

For at least 4,096 non-input nodes on AVX2 or AVX-512, plans with
a reverse map can also reuse forward storage across regions of 256 nodes.
Outputs, literals, values read by the reverse sweep and dependencies
crossing a region boundary stay live. For example, when multiplying an
active value by a constant, only the constant is needed in reverse.
The value buffer always leaves room for scalar recovery.

Within a region, an intermediate used only by the next operation can
share its destination if both operations are additions, subtractions,
multiplications or negations. A nonfinite result stays nonfinite through
these operations, including multiplication by zero. Checking the last
value in the chain therefore covers every intermediate. Native code
keeps the intermediate in a register when both operations execute in
the same call. The interpreter checks each arithmetic result as usual.
For long ranges of compiled values and adjoints on AVX2 and AVX-512,
the kernel checks four vectors together. It compares the largest exponent
in each lane with the all-ones exponent and checks any remaining vectors
individually.

An exponential usually needs only its output in reverse. For arguments
at or below −700 the scaled derivative also needs the original argument,
even when the exponential rounded to zero. The forward sweep detects
these blocks before releasing any temporary. For a short expression,
the checked pullback can recover its argument from saved operands using
the same packed additions, subtractions, multiplications, divisions and
negations. Each expression is limited to 16 operations, counting repeated
subexpressions on each visit. The planner retains the argument if recovery
would exceed that limit or require another operation, such as a user
callback. Recovery never repeats a callback or regenerates path data.

When an active exponential requires scaling, a compact first-order plan
marks the interval from the first affected operation through the last.
A group of exponentials counts as one forward span. Reverse spans that
intersect the interval use the checked rules. The other spans can still
run native code unless a singular square root requires a full check.
Directional sweeps retain their existing block-wide fallback.

Each optional map uses four bytes per node. The planner keeps a map
only when it saves more than that in one derivative workspace. Small graphs, scalar replay
and first-order views of an HVP plan retain direct addressing. The latter
need the full gradient history for second derivatives. An allocation
failure during optional planning also leaves the direct layout available.

Budget `workers * plan.workspaceBytes(mode) + plan.mappingBytes()` for
scratch and the shared map. Count the map once across copies of a plan,
including when you use a [loop reducer](reduction.md). The map belongs
to the plan even if the request only needs values. See the [projection
benchmark](../benchmarks/packed_reverse.md) for a worked example.

## Scalar tails and recovery

A final partial SIMD block or a checked retry uses the same workspace
as the preceding full block. For N nodes, a packed value array holds
at least 2N doubles, even on SSE2. Scalar prices use its first N doubles.
Scalar reverse replay borrows the next N for adjoints. Native literals
overwritten by either sweep are restored before the next SIMD block,
including after an exception. The sign and unit vectors stay intact.

This saves 8N bytes per worker for values and 16N for gradients compared
with a separate scalar workspace. Packed arrays are aligned to 64 bytes.
Caller buffers have the same [alignment rules](batch.md) as before.
Rebuild all consumers with the matching headers and library when upgrading.
The private [workspace layout](api-stability.md#package-selection-and-binaries)
has changed.

## Budgeting for price-only workloads

Both `Function` and `Accelerator` accept `WorkspaceMode::valuesOnly`.
This omits the adjoint buffers. The default supports both prices and
derivatives.

```cpp
const auto mode = af::WorkspaceMode::valuesOnly;
const auto bytesPerWorker = model.workspaceBytes(mode);
auto pricesOnly = model.createWorkspace(mode);
model.evaluate(pricesOnly, inputs, rows, values);
```

`workspaceBytes()` and `workspaceBytes(mode)` return the logical buffer
sizes as 64-bit byte counts even on Win32. Add the shared graph, any native
code pages, allocation overhead and caller buffers to estimate total memory.
The estimate does not guarantee that the host can allocate it. Check
`supportsDerivatives()` on the workspace when integrating generic code.
Requests for reverse, JVP, Jacobian or batch gradients with value-only
storage throw `std::invalid_argument` before writing derivative results.

## Choosing the instruction set

By default the extension selects the widest supported backend among AVX-512
(eight doubles), AVX2 (four), SSE2 (two) and scalar. It checks the compiled
variants, CPU features and OS register support at runtime. To pin a target
pass, for example, `af::Backend::avx2` as the second constructor argument.
An unavailable explicit target resolves to scalar. Query `af::isAvailable`
or inspect the resolved backend. Configure with `-DADJOINTFORGE_ENABLE_SIMD=OFF`
for a scalar-only build of the extension. Avoid global architecture flags such
as `-march=native` on a build intended for older processors.

CMake checks the target flags, feature macros and a sample of the
intrinsics used by each kernel. The configure step compiles the samples
without running them, so the build machine can have a different CPU.
A failed probe omits that kernel. Start in a fresh build directory after
changing the compiler, its flags or its SDK so cached probe results match
the toolchain. The installed package records its
[compiled variants](package-compatibility.md).

Each lane holds one scenario. Input rows, output weights, results and
gradients use the same row-major order as scalar replay. Full blocks
transpose square groups of doubles in registers (2×2, 4×4 or 8×8).
Remaining columns use individual loads and stores. Caller buffers need
no additional alignment or padding. All inputs are checked, including
unused columns. Repeated outputs retain declaration order when accumulating
weights. See the [wide portfolio benchmark](../benchmarks/tiles.md) for a
model with 128 inputs and 129 outputs.

Arithmetic, comparisons, selection, absolute
value and square root have packed implementations. The reverse sweep also
vectorizes min/max, logarithms, tangent and common cases of `exp` and division.
Transcendentals and range-sensitive derivatives can use scalar math in
each lane. Incomplete vectors use scalar replay.

For packed logarithms and normal distribution functions, see
[the vector math policy](vector-math.md).

### Optional SIMD exponential

For discounting or other smooth models, pass the fourth constructor argument
to `Accelerator`, `JvpAccelerator` or `HvpAccelerator`. The same setting works
with or without JIT.

```cpp
#include <adjointforge/acceleration.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    const auto rate = r.input();
    const auto f = r.finalize(100.0 * exp(-2.0 * rate));
    const af::Accelerator bond(f, af::Backend::automatic, af::Compilation::jit,
                               af::MathMode::vectorExp);
    auto w = bond.createWorkspace();
    std::vector<double> rates(257, 0.03), prices(257), risk(257);
    bond.evaluate(w, rates, rates.size(), prices, &risk);
    return prices.back() > 0.0 && risk.back() < 0.0 ? 0 : 1;
}
```

`MathMode::standard` remains the default. `mathMode()` reports the
requested policy. In `vectorExp` mode, a packed `exp` uses binary range
reduction, a degree-13 polynomial on the reduced interval and exact
power-of-two scaling. The whole vector uses the standard library if any
argument lies outside [−700, 700]. Scalar backends, partial scenario blocks
and scalar error recovery also use standard math. The change only applies
to recorded `exp` nodes. Derivatives reuse the resulting values with the
usual guard for scaled exponentials.

The approximation can change low bits. The regression test allows up to
three units in the last place against `std::exp` on its test inputs. This
test covers a sample of representable inputs. Small changes can affect branch
decisions and can be amplified by cancellation, division or singular
derivatives. Keep standard mode for sensitive comparisons or reproducible
scalar results. Use the default round-to-nearest environment and check both
values and derivatives on your own scenarios. The [bond benchmark](../benchmarks/vector_exp.md)
reports errors alongside timings for the same backend.

### Fused multiply-add

Record `adjointforge::fma(a, b, c)` to compute the product plus the addend
with one rounding. Ordinary `a * b + c` keeps two operations. The packed
interpreter and native compiler use hardware FMA for values, tangents
and repeated-addend pullbacks on AVX2 with FMA3 and on AVX-512F. If
the addend repeats a factor, its partials are combined before updating
the previous adjoint. SSE2 can still pack the reverse step for a distinct
addend or three identical operands. Operations requiring fusion without
hardware support use the [scalar rule](binary.md) lane by lane.

The [polynomial benchmark](../benchmarks/fused.md) compares these paths.
On a numerical error, the first unpublished block
is retried in scalar order to identify the failing row. Both branches of a
selection must have valid forward values.

The widest backend can lose to a narrower one on some CPUs or small batches.
Use [measured backend selection](tuning.md) to retain the fastest observed
plan or run the [benchmark](../benchmarks/acceleration.md) separately.

## Optional just-in-time compilation

Add `-DADJOINTFORGE_ENABLE_JIT=ON` to the configure command above. Both the
build option and the per-model request below are required. The header-only
library and default interpreter never allocate executable memory.

```cpp
// Given a finalized af::Function f
const af::Accelerator model(f, af::Backend::automatic, af::Compilation::jit);
auto scratch = model.createWorkspace();
std::cout << af::backendName(model.backend()) << " "
          << model.compiled() << " " << model.codeBytes() << '\n';
```

Construction generates native code for contiguous sequences of packed
addition, subtraction, multiplication and negation in both sweeps, plus
division in the forward sweep and square root in both sweeps. Explicit
fused multiply-add can run in all four sweeps on supported processors.
The reverse compiler also handles natural logarithms, `log1p`, exponentials,
`tan` and division by a passive denominator. The forward sweep can run
entirely through library math routines while the reverse sweep runs compiled
code. This includes a model consisting of a single `log` operation.

For a zero square root, a block uses the interpreted reverse sweep. This
preserves the zero derivative of an unused branch and raises a domain
error for a nonzero seed at the singularity. For `exp`, the default forward
pass calls the math library. The reverse pass normally reuses the result.
At or below −700 the [scaled derivative](#packed-reverse-storage) can
recover a contribution even if the exponential underflowed to zero.
Compact plans can still run native reverse code outside the affected
interval. Direct layouts use checked reverse execution for the block.

The kernel walks native reverse spans in descending node order. It
interprets each gap between spans in one loop, including any span that
needs the scaled exponential rule. When the block runs entirely in
the interpreter, that loop covers all non-input nodes. In both cases
the order of slot resets, derivative checks and user callbacks is the
same as in the original reverse sweep.

On compact first-order AVX2 and AVX-512 plans, the compiler groups
four to eight independent active exponentials within one 256-node region.
One native call computes their arguments. The SIMD kernel evaluates the
exponentials with the requested math policy, then a second native call
finishes the dependent arithmetic in graph order. Vector math can evaluate
two independent vectors together when all their arguments lie strictly
between −700 and 700. Each vector keeps its own fallback policy at the
limits and beyond them. A dependent exponential
or another interpreted operation ends the group. The compiler stores
values needed across the two native calls, including a product whose
only consumer adds an exponential. It checks all required slots before
the next region can reuse them. Reverse accumulation order stays the same.
The [discounted exposure benchmark](../benchmarks/packed_reverse.md#discounted-exposure)
measures this path for one and four workers.

`compiled()` means at least one region was emitted. `codeBytes()` includes
padding and excludes workspace and page rounding. Keep the accelerator alive
across batches to amortize setup. Copies share the plan and its code pages.
A compiled plan stores negative zero in an extra value slot for sign
changes and one in an extra adjoint slot for `log1p` and `tan`. The
compact reverse layout creates positive zero in a register to start new
sums. The [volatility swap benchmark](../benchmarks/transforms.md)
compares the two execution modes at each supported vector width.

The compiler selects an encoder once per plan. On AVX2 and AVX-512
it uses the SIMD width and the presence of a reverse slot map. Direct
plans, including JVP and HVP, skip the code for translating slots,
pinning seeds and writing back pending adjoints during register
eviction. SSE2 uses one encoder with optional adjoint mapping.
It loads a missing right operand with an unaligned load before overwriting
the left register. The encoder can therefore skip testing for a memory
operand on each SSE2 instruction. Both reverse sweeps skip passive and
cancelling operations before setting up their parent updates. The final
finiteness checks still cover their seeds. These choices add no data to
the generated plan or its workspaces.
AVX2 still checks for hardware FMA at runtime. Within each region
the encoder tracks up to six recently used values or adjoints in volatile
vector registers. When updating an adjoint, it uses the operand lookup
to discard the previous copy. On compact first-order AVX2 and AVX-512
plans, consecutive native arithmetic and unary pullbacks can pass an
intermediate seed directly through a register. Preloaded literals require
no derivative instructions, so a discount factor multiplied by a weight
can pass its seed to the exponential even if recording the weight placed
a constant between them. The encoder protects both the incoming and
outgoing seeds while updating the other parent. This requires a single
final contribution to the next pullback and a rule that propagates
nonfinite seeds to a checked slot. Repeated parents and cancellations
prevent this direct handoff.

Compact AVX plans can also keep sums in registers across intervening
pullbacks. For example, each payment adds to a running balance. The
balance seed can stay in a register while the payment is differentiated.
A later contribution consumes the previous sum in the recorded order.
On reaching an intermediate's own pullback, the encoder protects the
sum until both reads finish, then retires it before reusing its slot.
Only rules that propagate nonfinite seeds qualify. Input gradients keep
their fixed slots. Eviction and region exit write any pending sums to
memory before replay continues or checks for nonfinite results.

A handoff to a freshly cleared slot can reuse an already accumulated
adjoint. Under round-to-nearest with gradual underflow, adding positive
zero again preserves its sign. A raw product, even negative zero, still
gets the first addition to positive zero.
On wide AVX plans, a single unseeded input contribution can go directly
to its destination when the incoming sum is already accumulated. Repeated
inputs keep their running sums available for later contributions.
A forward operation can overwrite the register holding an adjacent
temporary after resolving both operands. An adjoint update can reuse
the register holding the previous sum. The read-only positive zero used
by first contributions stays separate. The register cache resets at
every region boundary.

On x64, compact AVX-512 regions can use up to four additional address
registers (R8 through R11, volatile on Windows and System V). Each
points to the middle of 256 consecutive 64-byte workspace slots. A
signed one-byte displacement reaches all 256 slots, saving three bytes
per access that previously needed a four-byte displacement. The encoder
keeps the original base for collisions and short direct accesses. For
regions of 24 through 4,096 nodes with enough code budget, it tries
the shorter encoding and retries with direct addresses if setup would
increase the region size. This changes neither the slot maps nor the
numeric workspace. Win32, SSE2 and AVX2 keep direct addressing.

In compact reverse sweeps, a native region can span comparisons and
selections between two passive values. Fixed threshold reports use this
case. The forward sweep still evaluates each comparison. The reverse
sweep sends no contribution to its condition and keeps the indicator
seed visible to the final finiteness check. A selection with an active
branch still uses the checked rule for that branch.

Each native forward span records the contiguous retained and temporary
slot ranges it writes. Replay checks every slot in both ranges before
reuse, without looking up individual node IDs. The [packed exposure
benchmark](../benchmarks/packed_reverse.md#netted-forward-exposure)
exercises this path across many payoff boundaries.

Before allocating the code buffer for a very large graph, the compiler
checks whether the instructions required by addition, subtraction and
multiplication already exceed 16 MiB. It accounts for active operands,
cancelling differences and the requested sweeps. This lower bound can
end compilation early. The exact limit still applies during encoding.
The estimate allows for omitted stores and redundant additions to zero.
Forward regions still respect
the temporary reuse boundaries even in a pure arithmetic chain.

The encoder writes directly into a private, non-executable mapping.
It checks each instruction against the available space. The initial
reservation depends on the operations and requested sweeps. If the
estimate is too small, a larger mapping briefly coexists with the old
one while copying the prefix. A plan that fits needs one mapping
throughout construction. See the [JIT construction benchmark](../benchmarks/jit_compile.md)
for timings and the [peak memory benchmark](../benchmarks/peak.md#concurrent-jit-construction)
for simultaneous builds.

Linux releases unused whole pages before publication. Windows commits
pages in chunks of up to 64 KiB during normal emission and decommits any
unused whole pages at publication. The remaining address reservation is
released with the plan. Account for it on Win32 when caching many plans.

Native code is supported on Windows x86 and x64 and Linux x64. Code pages
are written first and switched to read/execute before use. The generator
uses fixed instructions and checked offsets into workspace arrays. Values
and literals remain in those arrays. If the OS denies executable memory,
the host lacks an eligible backend, the function has no supported arithmetic,
or the plan exceeds the 16 MiB code budget or signed 32-bit displacement
range, evaluation uses the resolved interpreter. Builds without the JIT also
accept a JIT request and return `false` from `compiled()`. Keep compilation
disabled in environments that prohibit dynamic code.

Use the default floating-point environment with exceptions masked, round to
nearest, and gradual underflow. SIMD and generated instructions can set
floating-point status flags before replay identifies an invalid row. Avoid
fast-math when compiling models. During testing on a compatible x86 host,
`-DADJOINTFORGE_REQUIRE_JIT_TEST=ON` makes the test fail if actual code
generation is missing on SSE2 or another available vector backend.
