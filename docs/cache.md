# Reusing compiled models

Copies of an `Accelerator`, `JvpAccelerator` or `HvpAccelerator` share a prepared plan.
Services that handle several models can retain all three kinds in an
`AcceleratorCache` from the [acceleration library](acceleration.md).
Use `get` for values and reverse gradients, `getJvp` for
[directional derivatives](jvp.md) and `getHvp` for
[Hessian-vector products and dense Hessians](hvp.md).

```cpp
#include <adjointforge/cache.hpp>

int main() {
    namespace af = adjointforge;
    af::Recorder r;
    auto x = r.input();
    const auto f = r.finalize(x * x);
    af::AcceleratorCache cache(16, 8u * 1024u * 1024u);
    const auto first = cache.get(f, af::Backend::automatic, af::Compilation::jit);
    auto scratch = first.createWorkspace();
    auto again = cache.get(f, af::Backend::automatic, af::Compilation::jit);
    std::vector<double> inputs(513, 3.0), prices(513);
    again.evaluate(scratch, inputs, inputs.size(), prices);
    const auto second = cache.getHvp(f, af::Backend::automatic, af::Compilation::jit);
    auto h = second.createWorkspace();
    std::vector<double> matrix(1);
    second.hessian(h, {3.0}, matrix);
    return cache.stats().hits == 1 && cache.stats().entries == 2 &&
           prices.back() == 9.0 && matrix[0] == 2.0 ? 0 : 1;
}
```

The key includes the recorded program's identity, the plan type, the
requested backend, compilation mode and [math mode](acceleration.md#optional-simd-exponential).
Each lookup accepts an optional fourth argument such as `af::MathMode::vectorExp`.
Copies of the same `Function` hit with the same settings.
Independently recorded or optimized functions get separate entries even
when the arithmetic is identical. An automatic request and a pinned backend
also get separate entries. The cache keeps each resident program alive. Fallback to the
interpreter is cached too. Call `clear()` to retry after an environment change.

When the application needs all three operations, use `getHvp` once and
call [`firstOrder()` and `jvp()`](hvp.md#reuse-the-compiled-sweeps) on the
result. These handles use the same code and occupy a single cache entry.
Explicit calls to `get` and `getJvp` still prepare independent plans.

All types share one least-recently-used list. Each kind of plan uses its
own entry for the same function. A hit moves the requested plan to the
front. The first constructor argument bounds the total number of entries.
The optional second argument limits the sum of resident `codeBytes()`
and defaults to 16 MiB. A zero entry limit disables retention. A zero
code budget still allows interpreted plans. An oversized
plan is returned uncached without evicting other entries. This budget
excludes graph data, workspace buffers, page rounding, temporary generation
storage and handles held by callers. Copies and workspaces keep their plans
alive after eviction or cache destruction.

`get()`, `getJvp()`, `getHvp()`, `stats()` and `clear()` are thread-safe.
Lookup scans the resident list. Construction on a miss also holds the lock
to avoid duplicate builds.
Reuse the returned handle across batches to avoid lookup on every call.
Evaluation takes no cache lock. Use a separate workspace per in-flight
request. `stats()` reports entry count, native code bytes, hits, misses and
evictions. Clearing also resets all counters.

## Measure startup cost

The [cache benchmark](../benchmarks/cache.md) compares preparing a plan
with retrieving a resident one for both derivative orders. The
[example pricing library](../examples/portfolio) prepares two sessions from
the same serialized model and gives each its own workspaces.
