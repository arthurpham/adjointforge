# Reuse a compiled block in a long projection

When the same calculation updates one scalar balance many times, keep the
loop in the application and record one block. The [C++17 example](../examples/repeated.cpp)
computes the same payment loss as the [large graph](large_graph.md). It
keeps the payment, the current balance and their sensitivities in a
[small batch](../examples/repeated.hpp). The number of recorded operations
and the replay buffers stay bounded as the number of payments grows.

Use this technique when a fixed set of inputs drives one changing state.
It works best with few inputs and many steps. The application is
responsible for propagating derivatives between blocks. For a graph with
a different structure, the [checkpoint plan](checkpoint.md) handles
arbitrary dependencies without a hand-written update.

## Run and measure

Build the optional acceleration library and the examples. The default
mode requests native code. If compilation is unavailable the selected
backend can still interpret the block.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DADJOINTFORGE_BUILD_ACCELERATION=ON \
  -DADJOINTFORGE_ENABLE_JIT=ON -DADJOINTFORGE_BUILD_EXAMPLES=ON
cmake --build build --config Release --target adjointforge_repeated
./build/adjointforge_repeated --smoke
./build/adjointforge_repeated --large --benchmark
./build/adjointforge_repeated --large --benchmark --interpret
```

With Visual Studio, configure separate directories with `-A x64` and
`-A Win32`. Use `.\build\Release\adjointforge_repeated.exe`. The
default case has 262,144 steps. The smoke case has 4,099 steps to test a
partial block. The large case has 5,000,000 steps. All cases process
eight scenarios on one thread and verify every result against an
independent geometric series.

The large case records 64 steps once, replays that block 78,125 times,
then evaluates the [custom loss](custom.md). The two functions contain
134 nodes in total. With a partial block the final function also contains
the remaining steps. It is always evaluated, even for an exact multiple
of 64.

- Check the selected backend and the block HVP JIT flag. The latter
  reports whether any directional or curvature code was compiled for
  the reusable block. The final callback runs once per scenario.
- Plan setup times the two accelerator constructors once, excluding
  recording and workspace creation. The benchmark warms both plans,
  then reports the median of seven replays. Each replay includes the
  block loop, derivative updates and final loss. It excludes reset, checks
  and printing. Run both commands on the same machine before comparing.
- Workspace bytes cover the two HVP workspaces. Batch bytes cover all
  seven arrays in the helper. Count graph storage, executable code,
  allocator overhead and caller buffers separately. Code bytes exclude
  page rounding. The block length is a tuning choice. Short blocks
  increase call overhead. Long ones require more storage and compilation.

## Propagate both derivatives

Let `x` be the vector of fixed inputs, `v` a direction in that space and
`s(x)` the current state. Carry its gradient `g` and Hessian-vector
product `h`. The example starts with `s = x[0]`, so `g` starts as the
first basis vector and `h` starts at zero.

For every block, evaluate `F(x, s)` with the local direction
`(v, dot(g,v))`. The [HVP accelerator](hvp.md) returns the next state,
the partial derivatives `(F_x, F_s)` and the local Hessian-vector product
`(q_x, q_s)`. Differentiate the gradient update in direction `v` to get
the product update.

```text
g_next = F_x + F_s * g
h_next = q_x + q_s * g + F_s * h
```

Use the **old** gradient in both updates. This accounts for mixed
partials when a block depends on both the balance and the inputs.
[The nonlinear test](../tests/repeated.cpp) compares two input sensitivities
and both entries of the product against a fully recorded graph. The
test covers a custom binary terminal function and a batch with a scalar
tail.

## Adapt the example

Construct `repeated::Batch(rows, parameters)` with positive dimensions.
Pass row-major arrays of fixed inputs and directions to `reset`. Record
each transition with the fixed inputs in order and the state last. Pass
its accelerator and matching workspace to `advance`. Output zero becomes
the new state. Different blocks may use different functions with this
same input layout.

The result vectors are available through `values()`, `gradients()` and
`products()`. Read them before mutating the batch again. If an update
fails, discard the entire batch result. Call `reset` and restart the
loop. Use separate batch objects and workspaces for concurrent calls.

This is application code for smooth, well-scaled models. Every local
partial and every product, sum and directional derivative in the update
must fit in a finite double. Rounding and the order of differentiation
can differ from a single reverse pass through the expanded graph.
Validate tolerances with representative paths and independent results.
The helper initializes the balance from the first input. A different
initial balance requires matching initial derivatives.
