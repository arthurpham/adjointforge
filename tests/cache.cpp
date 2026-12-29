#include <adjointforge/cache.hpp>
#include <adjointforge/custom.hpp>
#include <future>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
constexpr auto jit = af::Compilation::jit;
constexpr auto automatic = af::Backend::automatic;

void check(bool valid) {
    if (!valid) throw std::runtime_error("Accelerator cache contract");
}

af::Function model() {
    af::Recorder r;
    auto x = r.input();
    return r.finalize(x * x + 3.0);
}

void evaluate(const af::Accelerator& a, af::BatchWorkspace& workspace) {
    std::vector<double> x(19, 2.0), y(19), g(19);
    a.evaluate(workspace, x, 19, y, &g);
    check(y == std::vector<double>(19, 7.0) && g == std::vector<double>(19, 4.0));
}

void capacity() {
    const auto x = model(), y = model(), z = model();
    af::AcceleratorCache cache(2);
    const auto first = cache.get(x, automatic, jit);
    auto scratch = first.createWorkspace();
    cache.get(y, automatic, jit);
    const auto copy = x;
    evaluate(cache.get(copy, automatic, jit), scratch);
    cache.get(z, automatic, jit); // y is least recently used
    evaluate(cache.get(x, automatic, jit), scratch);
    check(cache.stats().entries == 2 && cache.stats().hits == 2 &&
          cache.stats().misses == 3 && cache.stats().evictions == 1);
    cache.get(y, automatic, jit);
    check(cache.stats().misses == 4 && cache.stats().evictions == 2);
    cache.get(x, af::Backend::scalar, jit);
    cache.get(x, af::Backend::scalar, af::Compilation::interpret);
    check(cache.stats().misses == 6 && cache.stats().codeBytes == 0);
    evaluate(first, scratch); // survives eviction
    cache.clear();
    const auto s = cache.stats();
    check(!s.entries && !s.codeBytes && !s.hits && !s.misses && !s.evictions);
    evaluate(first, scratch);
}

void limits() {
    const auto x = model(), y = model();
    af::AcceleratorCache none(0);
    none.get(x);
    none.get(x);
    check(none.stats().misses == 2 && none.stats().entries == 0);
    const auto bytes = af::Accelerator(x, automatic, jit).codeBytes();
    if (!bytes) return;
    af::AcceleratorCache small(3, bytes - 1);
    small.get(x); // ordinary interpreter can stay
    check(small.get(x, automatic, jit).compiled());
    check(small.stats().entries == 1 && small.stats().codeBytes == 0);
    af::AcceleratorCache exact(3, bytes);
    exact.get(x, automatic, jit);
    exact.get(y, automatic, jit);
    check(exact.stats().entries == 1 && exact.stats().codeBytes == bytes &&
          exact.stats().evictions == 1);
}

void releaseCallbacks() {
    struct Capture {
        af::AcceleratorCache& cache;
        std::size_t& observed;
        Capture(af::AcceleratorCache& c, std::size_t& n) : cache(c), observed(n) {}
        ~Capture() { observed = cache.stats().entries; }
    };
    std::size_t observed = 99;
    af::AcceleratorCache cache(1);
    const auto populate = [&] {
        auto call = std::make_shared<Capture>(cache, observed);
        af::CustomUnary f([call](double x) { return x; }, [](double) { return 1.; });
        af::Recorder r;
        cache.get(r.finalize(f(r.input())));
    };
    populate();
    check(observed == 99);
    cache.clear();
    check(observed == 0);
    populate();
    cache.get(model());
    check(observed == 1 && cache.stats().evictions == 1);
}

void failedConstruction() {
    af::AcceleratorCache cache(2);
    const auto f = model();
    auto w = cache.get(f).createWorkspace();
    for (int i = 0; i < 2; ++i) {
        try {
            cache.get(f, automatic, jit, static_cast<af::MathMode>(99));
            throw std::runtime_error("Invalid math mode accepted");
        } catch (const std::invalid_argument&) {}
    }
    evaluate(cache.get(f), w);
    const auto s = cache.stats();
    check(s.entries == 1 && s.hits == 1 && s.misses == 3 && !s.evictions);
}

void concurrent() {
    const auto f = model();
    af::AcceleratorCache cache(2);
    std::promise<void> start;
    const auto go = start.get_future().share();
    std::vector<std::future<af::Accelerator>> jobs;
    jobs.reserve(8);
    try {
        for (int i = 0; i < 8; ++i) {
            jobs.emplace_back(std::async(std::launch::async, [&] {
                go.wait();
                const auto plan = cache.get(f, automatic, jit);
                auto scratch = plan.createWorkspace();
                evaluate(plan, scratch);
                return plan;
            }));
        }
    } catch (...) {
        start.set_value();
        throw;
    }
    start.set_value();
    auto scratch = jobs.front().get().createWorkspace();
    for (std::size_t i = 1; i < jobs.size(); ++i) evaluate(jobs[i].get(), scratch);
    const auto s = cache.stats();
    check(s.hits == 7 && s.misses == 1 && s.entries == 1);
}
} // namespace

int main() {
    capacity();
    limits();
    releaseCallbacks();
    failedConstruction();
    concurrent();
    af::AcceleratorCache cache(1);
    auto plan = cache.get(model(), automatic, jit);
    auto scratch = plan.createWorkspace();
    cache.clear();
    evaluate(plan, scratch);
}
