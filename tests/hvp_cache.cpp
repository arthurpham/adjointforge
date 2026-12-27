#include <adjointforge/cache.hpp>
#include <array>
#include <future>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
constexpr auto automatic = af::Backend::automatic;
constexpr auto scalar = af::Backend::scalar;
constexpr auto jit = af::Compilation::jit;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

af::Function model() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    return r.finalize(x*x*y + y*y);
}

// Reusing another handle's workspace tests plan identity as well as numerics.
void replay(const af::HvpAccelerator& a, af::HvpWorkspace& w) {
    constexpr std::size_t rows = 19;
    std::vector<double> x(2*rows), d(2*rows), v(rows), g(2*rows), h(2*rows);
    for (std::size_t i = 0; i < rows; ++i) {
        x[2*i] = static_cast<double>(i) - 5;
        x[2*i + 1] = 3;
        d[2*i] = 2;
        d[2*i + 1] = -3;
    }
    a.evaluate(w, x, d, rows, v, g, h);
    for (std::size_t i = 0; i < rows; ++i) {
        const double t = x[2*i];
        check(v[i] == 3*t*t + 9 && g[2*i] == 6*t && g[2*i + 1] == t*t + 6 &&
              h[2*i] == 12 - 6*t && h[2*i + 1] == 4*t - 6, "Cached HVP replay");
    }
}

void mixedLru() {
    const auto f = model(), copy = f, other = model();
    af::AcceleratorCache cache(2);
    const auto original = cache.getHvp(f, automatic, jit);
    auto w = original.createWorkspace();
    cache.get(f, automatic, jit);
    replay(cache.getHvp(copy, automatic, jit), w); // promote HVP above first-order
    cache.getHvp(other, automatic, jit);          // evict first-order
    cache.get(f, automatic, jit);                 // evict original HVP
    const auto rebuilt = cache.getHvp(f, automatic, jit);
    const auto s = cache.stats();
    check(s.entries == 2 && s.hits == 1 && s.misses == 5 && s.evictions == 3,
          "Plan kinds must share a single LRU");
    replay(original, w);
    try {
        replay(rebuilt, w);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Evicted HVP plan was reused");
}

void codeBudget() {
    const auto f = model();
    af::AcceleratorCache zero(5, 0);
    zero.get(f);
    check(!zero.getHvp(f).compiled(), "Default HVP compilation mode");
    check(zero.getHvp(f, scalar).backend() == scalar, "Pinned scalar backend");
    auto fallback = zero.getHvp(f, scalar, jit).createWorkspace();
    replay(zero.getHvp(f, scalar, jit), fallback);
    // Requested backend and mode remain distinct even on a scalar-only host.
    const auto initial = zero.stats();
    check(initial.entries == 4 && initial.hits == 1 && initial.misses == 4 &&
          !initial.codeBytes, "Interpreted cache keys or zero-byte budget");

    const af::HvpAccelerator direct(f, automatic, jit);
    const auto compiled = zero.getHvp(f, automatic, jit);
    check(compiled.backend() == direct.backend() && compiled.codeBytes() == direct.codeBytes() &&
          compiled.compiledHvp() == direct.compiledHvp(), "Budget changed execution mode");
    auto w = compiled.createWorkspace();
    const auto again = zero.getHvp(f, automatic, jit);
    const auto s = zero.stats();
    check(!s.codeBytes && !s.evictions, "Oversized code disturbed resident entries");
    if (!compiled.codeBytes()) {
        check(s.entries == 5 && s.hits == 2 && s.misses == 5, "Uncached JIT fallback");
        replay(again, w);
        return;
    }
    check(again.compiled() && s.entries == 4 && s.hits == 1 && s.misses == 6,
          "Oversized HVP must be returned uncached");
    replay(compiled, w);
    const auto ordinaryBytes = af::Accelerator(f, automatic, jit).codeBytes();
    if (!ordinaryBytes) return;

    // Each plan fits alone. Their combined size exceeds the budget by one.
    af::AcceleratorCache tight(4, ordinaryBytes + compiled.codeBytes() - 1);
    tight.get(f, automatic, jit);
    const auto h = tight.getHvp(f, automatic, jit);
    check(tight.stats().entries == 1 && tight.stats().codeBytes == h.codeBytes() &&
          tight.stats().evictions == 1, "HVP insertion failed to charge shared code bytes");
    tight.get(f, automatic, jit);
    check(tight.stats().entries == 1 && tight.stats().codeBytes == ordinaryBytes &&
          tight.stats().evictions == 2, "First-order insertion failed to release HVP bytes");
}

auto coldCallers() {
    const auto f = model();
    af::AcceleratorCache cache(2);
    using Handles = std::pair<af::Accelerator, af::HvpAccelerator>;
    // Declare the gate after the futures so a launch failure releases waiters.
    std::array<std::future<Handles>, 4> jobs;
    std::promise<void> start;
    const auto gate = start.get_future().share();
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        jobs[i] = std::async(std::launch::async, [&, gate, i] {
            gate.wait();
            if (i % 2) {
                const auto h = cache.getHvp(f, automatic, jit);
                return Handles{cache.get(f, automatic, jit), h};
            }
            return Handles{cache.get(f, automatic, jit), cache.getHvp(f, automatic, jit)};
        });
    }
    start.set_value();
    const auto first = jobs.front().get();
    auto w = first.second.createWorkspace();
    auto ordinary = first.first.createWorkspace();
    std::vector<double> inputs{2, 3}, values(1);
    for (std::size_t i = 1; i < jobs.size(); ++i) {
        const auto handles = jobs[i].get();
        replay(handles.second, w);
        handles.first.evaluate(ordinary, inputs, 1, values);
        check(values[0] == 21, "First-order plan mixed with HVP");
    }
    const auto s = cache.stats();
    check(s.entries == 2 && s.misses == 2 && s.hits == 2*jobs.size() - 2 && !s.evictions &&
          s.codeBytes == first.first.codeBytes() + first.second.codeBytes(),
          "Concurrent callers did not share one resident plan per kind");
    cache.clear();
    const auto empty = cache.stats();
    check(!empty.entries && !empty.hits && !empty.misses && !empty.evictions && !empty.codeBytes,
          "Mixed cache clear");
    replay(first.second, w);
    return std::make_pair(first.second, std::move(w));
}
} // namespace

int main() {
    mixedLru();
    codeBudget();
    auto kept = coldCallers();
    replay(kept.first, kept.second); // the function and cache have been destroyed
}
