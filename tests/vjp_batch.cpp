#include <adjointforge/batch.hpp>
#ifdef AF_TEST_ACCELERATION
#include <adjointforge/parallel.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;

namespace {
using Buffer = std::vector<double>;
using Evaluate = std::function<void(const Buffer&, std::size_t, Buffer&, const Buffer&, Buffer&)>;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected batch VJP error");
}

// Run exactly the same numerical and buffer contracts against each API.
void exercise(const af::Function& f, void (*test)(const Evaluate&),
              af::WorkspaceMode mode = af::WorkspaceMode::valuesAndGradients) {
    auto w = f.createWorkspace(mode);
    test([&](auto&&... args) { af::evaluateBatchVjp(f, w, args...); });

#ifdef AF_TEST_ACCELERATION
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                        af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        for (auto compilation : {af::Compilation::interpret, af::Compilation::jit}) {
            const af::Accelerator a(f, target, compilation);
            auto scratch = a.createWorkspace(mode);
            test([&](auto&&... args) { a.evaluateVjp(scratch, args...); });
        }
    }
    const af::Accelerator a(f, af::Backend::automatic, af::Compilation::jit);
    af::ParallelEvaluator pool(a, 3, mode, 1);
    test([&](auto&&... args) { pool.evaluateVjp(args...); });
#endif
}

void weighted(const Evaluate& evaluate) {
    constexpr std::size_t rows = 97; // Three partitions plus a scalar tail.
    Buffer inputs(2 * rows), seeds(5 * rows), values(5 * rows), gradients(2 * rows);
    for (std::size_t i = 0; i < rows; ++i) {
        const double scale = i % 3 == 0 ? 0x1p480 : i % 3 == 1 ? 0x1p-480 : -0.5;
        inputs[2 * i] = i % 11 == 0 ? 0.0 : 4.0;
        inputs[2 * i + 1] = static_cast<double>(i) - 48.0;
        seeds[5 * i] = scale;
        seeds[5 * i + 1] = inputs[2 * i] == 0.0 ? 0.0 : -3.0 * scale;
        seeds[5 * i + 2] = i % 2 == 0 ? 0.5 * scale : -scale;
        seeds[5 * i + 3] = 2.0 * scale;
        seeds[5 * i + 4] = -scale;
    }
    auto run = [&] {
        std::fill(values.begin(), values.end(), -99.0);
        std::fill(gradients.begin(), gradients.end(), -99.0);
        evaluate(inputs, rows, values, seeds, gradients);
    };
    auto verify = [&](std::size_t valid) {
        for (std::size_t i = 0; i < valid; ++i) {
            const double x = inputs[2 * i], y = inputs[2 * i + 1];
            const auto* v = values.data() + 5 * i;
            const auto* s = seeds.data() + 5 * i;
            check(v[0] == x * y && v[1] == std::sqrt(x) && v[2] == v[0] &&
                  v[3] == y && v[4] == 7, "VJP changed a forward value");
            // Duplicate output IDs accumulate. A zero seed skips sqrt'(0).
            const double weight = s[0] + s[2];
            const double root = x == 0.0 ? 0.0 : s[1] / (2 * std::sqrt(x));
            check(gradients[2 * i] == weight * y + root, "Wrong seeded x derivative");
            check(gradients[2 * i + 1] == weight * x + s[3], "Wrong seeded y derivative");
        }
        for (std::size_t k = 5 * valid; k < values.size(); ++k)
            check(std::isnan(values[k]), "Stale forward value after error");
        for (std::size_t k = 2 * valid; k < gradients.size(); ++k)
            check(std::isnan(gradients[k]), "Stale gradient after error");
    };

    run();
    verify(rows);
    const auto original = seeds;
    // The earlier error wins even when a different partition fails too.
    seeds[5 * 29 + 4] = std::numeric_limits<double>::quiet_NaN();
    seeds[5 * 53] = seeds[5 * 53 + 2] = (std::numeric_limits<double>::max)();
    rejects<std::domain_error>(run);
    verify(29);
    seeds[5 * 29 + 4] = original[5 * 29 + 4];
    rejects<std::overflow_error>(run);
    verify(53);
    seeds = original;
    // The seed itself is finite. Multiplication in the pullback overflows.
    seeds[5 * 77] = (std::numeric_limits<double>::max)();
    seeds[5 * 77 + 2] = 0.0;
    rejects<std::overflow_error>(run);
    verify(77);
    seeds = original;
    inputs[2 * (rows - 1)] = 0.0; // Nonzero root seed on the last row.
    rejects<std::domain_error>(run);
    verify(rows - 1);

    std::fill(seeds.begin(), seeds.end(), 0.0);
    run();
    verify(rows);
    inputs[2 * 5] = -1.0; // Zero seeds do not suppress invalid forward values.
    rejects<std::domain_error>(run);
    verify(5);
    inputs[2 * 5] = inputs[2 * (rows - 1)] = 4.0;
    seeds = original;
    run();
    verify(rows);
}

void buffers(const Evaluate& evaluate) {
    Buffer in{3, 5}, out{1, 2}, grad{7, 9}, seeds{2, -3};
    Buffer empty, small(1), large(3);
    auto invalid = [&](Buffer& x, Buffer& y, Buffer& s, Buffer& g) {
        rejects<std::invalid_argument>([&] { evaluate(x, 1, y, s, g); });
    };
    invalid(in, out, small, grad);
    invalid(in, out, large, grad);
    invalid(in, in, seeds, grad);
    invalid(in, out, seeds, in);
    invalid(in, out, seeds, out);
    invalid(in, seeds, seeds, grad);
    invalid(in, out, seeds, seeds);
    check(in == Buffer{3, 5} && out == Buffer{1, 2} && grad == Buffer{7, 9} &&
          seeds == Buffer{2, -3}, "Validation modified a buffer");
    evaluate(in, 1, out, in, grad); // Both read-only arguments may share storage.
    check(out == Buffer{15, 8} && grad == Buffer{20, 14}, "Shared inputs and seeds");
    Buffer v, g;
    evaluate(empty, 0, v, empty, g);
}

void valuesOnly(const Evaluate& evaluate) {
    Buffer out{1, 2}, grad{7, 9};
    rejects<std::invalid_argument>([&] { evaluate({3, 5}, 1, out, {2, -3}, grad); });
    check(out == Buffer{1, 2} && grad == Buffer{7, 9}, "Value-only workspace wrote results");
}

void constants(const Evaluate& evaluate) {
    Buffer inputs, values(33), seeds(33, 2.0), gradients;
    evaluate(inputs, 33, values, seeds, gradients);
    check(values == Buffer(33, -3.0) && gradients.empty(), "Constant-only batch");
}
} // namespace

int main() {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    auto product = x * y;
    exercise(r.finalize({product, sqrt(x), product, y, 7.0}), weighted);
    const auto pair = r.finalize({product, x + y});
    exercise(pair, buffers);
    exercise(pair, valuesOnly, af::WorkspaceMode::valuesOnly);
    af::Recorder fixed;
    exercise(fixed.finalize(fixed.constant(-3.0)), constants);
}
