# Reusing compiled models

Keeping an `Accelerator` alive and copying it shares its prepared plan. For
services that receive requests for several recorded models, an application
can own an `AcceleratorCache` from the [acceleration library](acceleration.md).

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
    return cache.stats().hits == 1 && prices.back() == 9.0 ? 0 : 1;
}
```

The key is the recorded program's identity, the requested backend and the
compilation mode. Copies of the same `Function` hit. Independently recorded
or optimized functions get separate entries even when the arithmetic is
identical. An automatic request and a pinned backend also get separate
entries. The cache keeps each resident program alive. Fallback to the
interpreter is cached too. Call `clear()` to retry after an environment change.

Entries are evicted in least-recently-used order. The first constructor
argument bounds the number of entries. The optional second argument limits
the sum of resident `codeBytes()` and defaults to 16 MiB. Zero entries
disables retention. Zero bytes still allows interpreted plans. An oversized
plan is returned uncached without evicting other entries. This budget
excludes graph data, workspace buffers, page rounding, temporary generation
storage and handles held by callers. Copies and workspaces keep their plans
alive after eviction or cache destruction.

`get()`, `stats()` and `clear()` are thread-safe. Lookup scans the resident
list. Construction on a miss also holds the lock to avoid duplicate builds.
Reuse the returned handle across batches to avoid lookup on every call.
Evaluation takes no cache lock. Use a separate workspace per in-flight
request. `stats()` reports entry count, native code bytes, hits, misses and
evictions. Clearing also resets all counters.

## Measure startup cost

Build `adjointforge_cache_benchmark` with the [acceleration benchmark
options](../benchmarks/acceleration.md). Run it without arguments for seven
samples of 100 fresh plans and 50,000 cache hits each. The reported medians
include releasing each returned handle. The cache holds one resident model
and the benchmark runs on a single thread. Construction includes native code
generation when available. Timings exclude the separately checked replay,
workspace creation and recording. Use `--smoke` for CI validation.
