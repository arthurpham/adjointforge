# Running a large graph in C++17

The [projection example](../examples/large_graph.cpp) records a stream of
level payments, applies an application-defined loss and computes its
gradient and a Hessian-vector product. It uses only the header-only core.
The largest case has 10,000,003 nodes. Use a Release build when measuring
memory or comparing run times. For this particular recurrence you can also
[reuse one compiled block](repeated.md) and keep the loop in the application.
That example carries the balance and its derivatives between blocks.

```sh
cmake -S . -B build -DADJOINTFORGE_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target adjointforge_projection
./build/adjointforge_projection --smoke
./build/adjointforge_projection --large
./build/adjointforge_projection --large --snapshot
```

With Visual Studio, configure with `-A x64` or `-A Win32` in separate build
directories and run `.\build\Release\adjointforge_projection.exe`. The
default size is 262,144 steps. The smoke case uses 4,099 steps to exercise
a partial block. The large case uses 5,000,000 steps. Allow at least
600 MiB of free address space for the large snapshot comparison and
check the limits of any 32-bit process.

## Where the memory goes

1. Record a 256-step payment block. [Call it](composition.md) repeatedly
   to avoid constructing individual scalar expressions on every step.
   This copies the operations into the final graph. Every step still
   needs a multiply and an add.
2. [Reserve the node array](optimization.md#reserve-recording-storage)
   before recording. Declare the input first. Pass the finished graph
   to the function with [`finalizeAndReset`](optimization.md#transfer-a-recording).
   Successful transfer retires the old scalar handles. Use `--snapshot`
   to keep the recording usable and pay for a separate graph during
   finalization.
3. Build the [sparse plan](sparse.md) and [checkpoint plan](checkpoint.md)
   in sequence so that their temporary buffers can be released between
   constructions. Both plans share the same immutable function. The
   example retains both workspaces to show their costs. An application
   can create only the workspace it needs.
4. Reuse plans across calls. For each additional worker, allocate private
   scratch and caller buffers. [Checkpointing](checkpoint.md#memory-and-time)
   saves memory by repeating some calculations in the reverse sweep.
   All [callbacks](custom.md) must tolerate repeated and concurrent calls.

For the large case with the default block size, the example reports
a 10,000,003-byte shared slot map, 87,640 bytes of first-order scratch
and 175,280 bytes of second-order scratch. These figures exclude the
graph itself, plan metadata, callbacks, allocator overhead and caller
buffers. At 24 bytes per node the node array alone occupies about 229 MiB.
Process memory also includes the runtime and any temporary allocations.

On Linux, a separate shell can limit the address space of the child process
in KiB. This example uses a 256 MiB limit. Whether the process fits depends
on the compiler, allocator, linked libraries and build options.

```sh
(ulimit -v 262144 && ./build/adjointforge_projection --large)
```

An allocation failure prints a diagnostic and returns 3. The tests check
the results at normal process limits. The [preparation benchmark](../benchmarks/preparation.md)
measures additional live allocations separately for each operation.

## Independent checks

The initial balance is one payment. Each step multiplies the previous
balance by the discount factor `d` and adds another payment `x`. After
`n-1` steps the normalized balance is `s*x`, where
`s = (1 - d^n) / (n * (1 - d))`. The [custom unary rule](custom.md#a-unary-rule)
returns half the squared difference between that normalized balance
and a target. It captures the normalization factor by value.

The example computes `s` independently with `log` and `expm1`. It checks
the loss, both gradient estimates against `s * (s*x - target)` and
the Hessian-vector product against `s*s*direction`. A failed comparison
returns a nonzero exit code.
