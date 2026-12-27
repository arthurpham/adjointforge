#include <adjointforge/batch.hpp>
#ifdef AF_TEST_ACCELERATION
#include <adjointforge/parallel.hpp>
#endif
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cstdint>
#include <vector>

namespace af = adjointforge;

namespace {
void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected buffer view error");
}

template<class Evaluate, class Vjp>
void contract(Evaluate evaluate, Vjp vjp) {
    constexpr std::size_t rows = 67, n = 2 * rows;
    // Four adjacent ranges, all at odd offsets. Keep a guard at each end.
    constexpr double guard = -1234.5;
    std::vector<double> storage(4 * n + 2, guard);
    auto* x = storage.data() + 1;
    auto* y = x + n;
    auto* g = y + n;
    auto* s = g + n;
    for (std::size_t i = 0; i < rows; ++i) {
        x[2 * i] = 4;
        x[2 * i + 1] = static_cast<double>(i) - 20;
        s[2 * i] = i % 2 ? -0.5 : 2;
        s[2 * i + 1] = 3;
    }
    const af::BatchView batch{rows, {x, n}, {y, n}};
    const af::BufferView grad{g, n};
    const af::ConstBufferView weights{s, n};

    auto verify = [&](std::size_t valid, const double* seeds, unsigned output = 0) {
        for (std::size_t i = 0; i < valid; ++i) {
            const double b = static_cast<double>(i) - 20;
            const double u = seeds ? seeds[2 * i] : double(output == 0);
            const double v = seeds ? seeds[2 * i + 1] : double(output == 1);
            check(y[2 * i] == 4 * b && y[2 * i + 1] == 2 + b, "Wrong view values");
            check(g[2 * i] == u * b + 0.25 * v && g[2 * i + 1] == 4 * u + v,
                  "Wrong view gradients");
        }
        for (std::size_t k = 2 * valid; k < n; ++k)
            check(std::isnan(y[k]) && std::isnan(g[k]), "Stale failed view suffix");
        check(storage.front() == guard && storage.back() == guard, "View overrun");
    };

    const af::BatchView empty{0, {nullptr, 0}, {nullptr, 0}};
    evaluate(empty);
    vjp(empty, af::ConstBufferView{nullptr, 0}, af::BufferView{nullptr, 0});
    const auto before = storage;
    const af::BufferView missing{nullptr, n};
    const af::ConstBufferView absent{nullptr, n};
    rejects<std::invalid_argument>([&] { evaluate(af::BatchView{rows, absent, batch.values}); });
    rejects<std::invalid_argument>([&] { evaluate(af::BatchView{rows, batch.inputs, missing}); });
    rejects<std::invalid_argument>([&] { evaluate(batch, missing); });
    rejects<std::invalid_argument>([&] { vjp(batch, absent, grad); });
    rejects<std::invalid_argument>([&] { vjp(batch, af::ConstBufferView{s, n - 1}, grad); });
    const auto huge = (std::numeric_limits<std::size_t>::max)() / 2 + 1;
    rejects<std::length_error>([&] { evaluate(af::BatchView{huge, empty.inputs, empty.values}); });

    // A single shared double is enough to make a writable range invalid.
    rejects<std::invalid_argument>([&] { evaluate(af::BatchView{rows, batch.inputs, {y - 1, n}}); });
    rejects<std::invalid_argument>([&] { evaluate(batch, af::BufferView{x - 1, n}); });
    rejects<std::invalid_argument>([&] { evaluate(batch, af::BufferView{g - 1, n}); });
    rejects<std::invalid_argument>([&] { vjp(batch, af::ConstBufferView{y - 1, n}, grad); });
    rejects<std::invalid_argument>([&] { vjp(batch, af::ConstBufferView{s - 1, n}, grad); });
    check(before == storage, "Invalid views changed caller memory");

    evaluate(batch);
    for (std::size_t i = 0; i < rows; ++i) {
        check(y[2 * i] == 4 * x[2 * i + 1] && y[2 * i + 1] == 2 + x[2 * i + 1],
              "Wrong values-only replay");
        check(g[2 * i] == guard && g[2 * i + 1] == guard, "Unexpected gradient writes");
    }
    evaluate(batch, grad);
    verify(rows, nullptr);
    evaluate(batch, grad, 1);
    verify(rows, nullptr, 1);
    vjp(batch, weights, grad);
    verify(rows, s);
    // Read-only inputs and seeds may partially overlap.
    vjp(batch, af::ConstBufferView{x - 1, n}, grad);
    verify(rows, x - 1);

    s[2 * 29] = std::numeric_limits<double>::quiet_NaN();
    rejects<std::domain_error>([&] { vjp(batch, weights, grad); });
    verify(29, s);
    s[2 * 29] = -0.5;
    vjp(batch, weights, grad);
    verify(rows, s);
    x[2 * 45] = 0.0;
    rejects<std::domain_error>([&] { evaluate(batch, grad, 1); });
    verify(45, nullptr, 1);
    x[2 * 45] = 4;
    vjp(batch, weights, grad);
    verify(rows, s);
    for (std::size_t k = 0; k < n; ++k)
        check(x[k] == before[k + 1] && s[k] == before[3 * n + 1 + k], "Read-only view changed");
}
} // namespace

int main() {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    const auto f = r.finalize({x * y, sqrt(x) + y});
    auto w = f.createWorkspace();
#if defined(_MSC_VER) && defined(_M_IX86) && !defined(__clang__)
    // Exercise genuine Win32 double subobjects with only four-byte
    // alignment, even when the compiler happens to align the stack to 8.
#pragma pack(push, 4)
    struct Local {
        std::uint32_t guard;
        double inputs[2], values[2], gradients[2];
    };
#pragma pack(pop)
    alignas(8) Local local{42, {4, 2}, {}, {}};
    check(reinterpret_cast<std::uintptr_t>(local.inputs) % 8 == 4, "Win32 layout");
    const af::BatchView packed{1, {local.inputs, 2}, {local.values, 2}};
    af::evaluateBatchVjp(f, w, packed, packed.inputs, {local.gradients, 2});
    check(local.values[0] == 8 && local.values[1] == 4 &&
          local.gradients[0] == 8.5 && local.gradients[1] == 18 && local.guard == 42,
          "Win32 local double arrays");
#endif
    contract([&](auto... args) { af::evaluateBatch(f, w, args...); },
             [&](auto... args) { af::evaluateBatchVjp(f, w, args...); });
#ifdef AF_TEST_ACCELERATION
    const af::Accelerator a(f, af::Backend::automatic, af::Compilation::jit);
    auto scratch = a.createWorkspace();
    contract([&](auto... args) { a.evaluate(scratch, args...); },
             [&](auto... args) { a.evaluateVjp(scratch, args...); });
    af::ParallelEvaluator pool(a, 3, af::WorkspaceMode::valuesAndGradients, 1);
    contract([&](auto... args) { pool.evaluate(args...); },
             [&](auto... args) { pool.evaluateVjp(args...); });
#endif
}
