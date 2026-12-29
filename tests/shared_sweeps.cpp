#include "custom_model.hpp"
#include <adjointforge/cache.hpp>
#include <adjointforge/parallel.hpp>
#include <cmath>
#include <future>
#include <utility>

namespace {
using namespace custom_test;
constexpr auto jit = af::Compilation::jit;

void combinations(af::Backend backend, af::Compilation mode, af::MathMode math) {
    const auto f = model();
    af::AcceleratorCache cache(1);
    const auto full = cache.getHvp(f, backend, mode, math);
    auto r = full.firstOrder().createWorkspace();
    auto j = full.jvp().createWorkspace();
    const auto other = cache.getHvp(f, backend, mode, math);
    const auto reverse = other.firstOrder();
    const auto forward = other.jvp();
    auto h = other.createWorkspace();
    const auto stats = cache.stats();
    check(stats.misses == 1 && stats.hits == 1 && stats.entries == 1 &&
          stats.codeBytes == full.codeBytes(), "Shared code counted more than once");
    cache.clear();
    auto consistent = [&](const auto& a) {
        check(a.backend() == full.backend() && a.width() == full.width() &&
              a.compiled() == full.compiled() && a.codeBytes() == full.codeBytes() &&
              a.mathMode() == math, "View lost plan settings");
    };
    consistent(reverse);
    consistent(forward);
    const auto packed = full.width() > 1 ? (f.nodeCount() + (full.compiled() ? 1u : 0u))*full.width() : 0;
    const auto bytes = sizeof(double)*(packed ? packed : f.nodeCount());
    check(reverse.workspaceBytes(af::WorkspaceMode::valuesOnly) == bytes &&
          reverse.workspaceBytes() == 2*bytes && forward.workspaceBytes() == 2*bytes &&
          full.workspaceBytes() == 2*bytes + 2*f.nodeCount()*full.width()*sizeof(double),
          "View allocated second-order buffers");

    const Index rows = 4*full.width() + 1;
    Data x, d, values, tangents, prices, gradient, products, seeds(5*rows);
    for (Index i = 0; i < rows; ++i) {
        const double a = static_cast<double>(i%7)-3;
        const double b = static_cast<double>(i%5)-2;
        const Reference ref(a,b,1,-2);
        x.insert(x.end(), {a,b});
        d.insert(d.end(), {1,-2});
        values.insert(values.end(), ref.values.begin(), ref.values.end());
        prices.push_back(ref.values[0]);
        gradient.insert(gradient.end(), ref.gradient.begin(), ref.gradient.end());
        tangents.insert(tangents.end(), ref.tangents.begin(), ref.tangents.end());
        products.insert(products.end(), ref.product.begin(), ref.product.end());
        seeds[5*i] = 1;
    }
    Data v(rows), g(x.size()), p(x.size());
    other.evaluate(h, x, d, rows, v, g, p);
    check(v == prices && g == gradient && p == products, "Shared HVP");
    Data y(values.size()), t(y.size());
    forward.evaluate(j, x, d, rows, y, t);
    check(y == values && t == tangents, "Shared directional sweep");
    auto lean = reverse.createWorkspace(af::WorkspaceMode::valuesOnly);
    full.firstOrder().evaluate(lean, x, rows, y);
    check(y == values, "Shared forward sweep");
    reverse.evaluateVjp(r, x, rows, y, seeds, g);
    check(y == values && g == gradient, "Shared reverse sweep");

    // An independently prepared plan cannot reuse the shared workspace.
    const af::HvpAccelerator independent(f, backend, mode, math);
    rejects<std::invalid_argument>([&] { independent.firstOrder().evaluate(r, x, rows, y); });
    rejects<std::invalid_argument>([&] { independent.jvp().evaluate(j, x, d, rows, y, t); });
}

void lifetime() {
    auto views = [] {
        af::Recorder recorder;
        auto x = recorder.input();
        const auto f = recorder.finalize({x*x+1, x-2});
        const af::HvpAccelerator full(f, af::Backend::automatic, jit);
        return std::make_pair(full.firstOrder(), full.jvp());
    }();
    constexpr Index rows = 65;
    const Data x(rows, 3), d(rows, -2);
    auto other = std::async(std::launch::async, [&] {
        af::ParallelJvpEvaluator pool(views.second, 2, 1);
        Data y(2*rows), t(y.size());
        for (Index i = 0; i < 16; ++i) {
            pool.evaluate(x, d, rows, y, t);
            for (Index k = 0; k < rows; ++k)
                check(y[2*k] == 10 && y[2*k+1] == 1 && t[2*k] == -12 && t[2*k+1] == -2,
                      "Directional lifetime");
        }
    });
    af::ParallelEvaluator pool(views.first, 2, af::WorkspaceMode::valuesAndGradients, 1);
    Data y(2*rows), g(rows);
    for (Index i = 0; i < 16; ++i) {
        pool.evaluate(x, rows, y, &g, i%2);
        for (Index k = 0; k < rows; ++k)
            check(y[2*k] == 10 && y[2*k+1] == 1 && g[k] == (i%2 ? 1 : 6), "Reverse lifetime");
    }
    other.get();
}

void fallback() {
    af::Recorder recorder;
    auto x = recorder.input();
    const af::HvpAccelerator full(recorder.finalize({af::sqrt(x), x+2}), af::Backend::automatic, jit);
    const auto a = full.firstOrder();
    const auto b = full.jvp();
    auto r = a.createWorkspace();
    auto j = b.createWorkspace();
    Data inputs(19,4), d(19,1), y(38), t(38), g(19);
    inputs[3] = 0;
    a.evaluate(r, inputs, 19, y, &g, 1);
    check(y[6] == 0 && g == Data(19,1), "Inactive singular derivative");
    rejects<std::domain_error>([&] { b.evaluate(j, inputs, d, 19, y, t); });
    for (Index k = 0; k < 19; ++k)
        check(k < 3 ? y[2*k] == 2 && t[2*k] == 0.25 : std::isnan(y[2*k]) && std::isnan(t[2*k]),
              "Shared directional error suffix");
    inputs[3] = 4;
    b.evaluate(j, inputs, d, 19, y, t);
    check(t[6] == 0.25 && t.back() == 1, "Reuse after recovery");
}
} // namespace

int main() {
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        combinations(target, af::Compilation::interpret, af::MathMode::standard);
        combinations(target, jit, af::MathMode::vectorMath);
    }
    lifetime();
    fallback();
}
