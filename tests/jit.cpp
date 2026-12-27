#include <adjointforge/acceleration.hpp>
#include <adjointforge/optimize.hpp>
#include <cmath>
#include <future>
#include <random>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;

namespace {
using Backend = af::Backend;
using Buffer = std::vector<double>;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void compare(const Buffer& actual, const Buffer& reference, const char* name) {
    for (std::size_t i = 0; i < reference.size(); ++i)
        check(std::abs(actual[i] - reference[i]) <= 1e-11 * (1.0 + std::abs(reference[i])), name);
}

af::Function model(bool mixed) {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto z = r.input();
    auto p = (sqrt(2.0 + x * x) - 0.25 * y) / (1.0 + z * z);
    for (int i = 0; i < 16; ++i) {
        p = 0.5 * (p * x + y) - z;
        if (mixed && i == 7) {
            // Scalar math between two long arithmetic regions.
            p = af::select(x > y, sin(p), log(1.0 + p * p));
        }
    }
    return r.finalize({p * p + p, -p + x * x, p + p, p - p});
}

void verify(const af::Function& f, const af::Accelerator& accelerator, unsigned seed) {
    std::mt19937 random(seed);
    auto scalar = f.createWorkspace();
    auto scratch = accelerator.createWorkspace();
    // At least two full blocks and a remainder for all supported widths.
    constexpr std::size_t rows = 35;
    Buffer inputs(rows * f.inputCount()), values(rows * f.outputCount());
    Buffer expected(values.size()), gradient(inputs.size()), reference(inputs.size());
    for (int pass = 0; pass < 3; ++pass) {
        for (auto& x : inputs) x = static_cast<double>(random() % 2049) / 1024.0 - 1.0;
        af::evaluateBatch(f, scalar, inputs, rows, expected);
        accelerator.evaluate(scratch, inputs, rows, values);
        compare(values, expected, "JIT value-only replay");
        for (std::size_t k = 0; k < f.outputCount(); ++k) {
            af::evaluateBatch(f, scalar, inputs, rows, expected, &reference, k);
            accelerator.evaluate(scratch, inputs, rows, values, &gradient, k);
            compare(values, expected, "JIT outputs");
            compare(gradient, reference, "JIT derivatives");
        }
    }
}

void registerReuse(Backend request) {
    if (request == Backend::automatic || request == Backend::scalar || !af::isAvailable(request))
        return;

    // Identical operation sequence and displacement sizes. Repeated
    // input slots fit the cache, whereas cycling through twelve causes eviction.
    std::size_t reusedBytes = 0;
    for (bool reuse : {true, false}) {
        af::Recorder r;
        std::vector<af::Scalar> x;
        for (int i = 0; i < 20; ++i) x.push_back(r.input());
        auto p = x[0];
        for (std::size_t i = 0; i < 36; ++i) {
            const auto v = x[8 + (reuse ? 0 : i % 12)];
            p = v * p + v;
        }
        const auto f = r.finalize({p, p * p, p + p});
        const af::Accelerator jit(f, request, af::Compilation::jit);
        if (!jit.compiled()) continue;
        verify(f, jit, 595);
        if (reuse) reusedBytes = jit.codeBytes();
        else if (reusedBytes) check(reusedBytes < jit.codeBytes(), "Expected register reuse");
    }
}

void displacementBoundaries(Backend request) {
    if (request == Backend::automatic || request == Backend::scalar || !af::isAvailable(request))
        return;
    // Signed byte displacements end at slots 7 (SSE2) and 3 (AVX2).
    // For full EVEX tuples, the byte counts vectors and ends at slot 127.
    const std::size_t limit = request == Backend::sse2 ? 7 : request == Backend::avx2 ? 3 : 127;
    std::size_t compact = 0;
    for (auto count : {limit, limit + 1, limit + 2}) {
        af::Recorder r;
        auto first = r.input();
        for (std::size_t i = 1; i + 1 < count; ++i) (void)r.input();
        auto last = r.input();
        // Sweep across the boundary with both the final operand and first result.
        const auto f = r.finalize(first * last);
        const af::Accelerator jit(f, request, af::Compilation::jit);
        if (!jit.compiled()) continue;
        verify(f, jit, 401);
        if (count == limit) compact = jit.codeBytes();
        if (count == limit + 2 && compact)
            check(compact < jit.codeBytes(), "Expected compact slot addressing");
    }
}

void replay(Backend request, bool mixed) {
    const auto f = af::optimize(model(mixed));
    const af::Accelerator ordinary(f, request);
    const af::Accelerator jit(f, request, af::Compilation::jit);
    std::cout << af::backendName(request) << " -> " << af::backendName(jit.backend())
              << " " << jit.codeBytes() << " bytes\n";
    check(!ordinary.compiled() && ordinary.codeBytes() == 0, "Default mode compiled code");
    check(jit.backend() == ordinary.backend(), "JIT changed backend selection");
    check(jit.compiled() == (jit.codeBytes() != 0), "JIT code size");
    if (jit.backend() == Backend::scalar || !af::isAvailable(request))
        check(!jit.compiled(), "Expected an interpreted fallback");
#ifdef AF_EXPECT_JIT
    if (request == Backend::sse2 || jit.backend() != Backend::scalar)
        check(jit.compiled(), "Missing native code");
#elif !defined(AF_ALLOW_JIT)
    check(!jit.compiled(), "Unexpected JIT on fallback build");
#endif
    // Shared execution plan. Each worker prepares its own workspace.
    auto other = std::async(std::launch::async, [&] { verify(f, jit, 42); });
    verify(f, jit, 73);
    other.get();
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Missing numerical exception during JIT replay");
}

void constants(Backend request) {
    af::Recorder r;
    auto x = r.input();
    const auto f = r.finalize({-x, 2.0 * x + 3.0, x - x, r.constant(-0.0)});
    const af::Accelerator jit(f, request, af::Compilation::jit);
    auto scratch = jit.createWorkspace();
    Buffer inputs(19), values(76), gradients(19);
    for (double zero : {-0.0, 0.0}) {
        std::fill(inputs.begin(), inputs.end(), zero);
        jit.evaluate(scratch, inputs, 19, values, &gradients);
        for (std::size_t row = 0; row < inputs.size(); ++row) {
            check(std::signbit(values[4 * row]) != std::signbit(zero), "Negated zero");
            check(std::signbit(values[4 * row + 3]), "Literal sign");
            check(gradients[row] == -1 && values[4 * row + 1] == 3, "Literal reuse");
        }
    }
    const af::Accelerator constantOnly(r.finalize(r.constant(1.0)), request, af::Compilation::jit);
    check(!constantOnly.compiled(), "Pointless compilation of constants");
}

void reverseOverflow(Backend request) {
    // All values are finite. A nonfinite adjoint must fail even when the
    // reverse sweep later reaches a self-subtraction with zero derivative.
    for (bool cancel : {false, true}) {
        af::Recorder r;
        auto x = r.input();
        auto gate = r.input();
        auto temp = cancel ? (x - x) : x;
        auto huge = temp * 1e200 * 1e200;
        const af::Accelerator jit(r.finalize(af::select(gate > 0.0, huge, x)), request,
                                  af::Compilation::jit);
        auto scratch = jit.createWorkspace();
        Buffer inputs(38), values(19), gradients(38);
        inputs[19] = 1.0; // row 9, in a full SIMD block
        jit.evaluate(scratch, inputs, 19, values);
        auto evaluate = [&] { jit.evaluate(scratch, inputs, 19, values, &gradients); };
        rejects<std::overflow_error>(evaluate);
        for (std::size_t row = 0; row < 19; ++row) {
            if (row < 9)
                check(values[row] == 0.0 && gradients[2 * row] == 1.0, "Reverse prefix");
            else
                check(std::isnan(values[row]) && std::isnan(gradients[2 * row]) &&
                      std::isnan(gradients[2 * row + 1]), "Reverse suffix");
        }
        inputs[19] = 0.0;
        evaluate();
        check(gradients[18] == 1.0, "Workspace recovery after reverse overflow");
    }
}

void recovery(Backend request) {
    af::Recorder r;
    auto x = r.input();
    auto expression = 1.0 / (x * x + 1.0) + 2.0 * sqrt(x) - 3.0;
    const af::Accelerator jit(r.finalize(expression), request, af::Compilation::jit);
    auto scratch = jit.createWorkspace();
    Buffer inputs(19, 1.0), values(inputs.size()), gradients(inputs.size());
    auto evaluate = [&] { jit.evaluate(scratch, inputs, inputs.size(), values, &gradients); };
    evaluate();
    // Negative root, singular reverse and an overflow hidden by a reciprocal.
    for (double bad : {-4.0, 0.0, 1e200}) {
        inputs[9] = bad;
        if (bad > 0) rejects<std::overflow_error>(evaluate);
        else rejects<std::domain_error>(evaluate);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (i < 9) check(values[i] == -0.5 && gradients[i] == 0.5, "Lost valid prefix");
            else check(std::isnan(values[i]) && std::isnan(gradients[i]), "Stale failed row");
        }
        inputs[9] = 1.0;
        evaluate();
        check(values[9] == -0.5 && gradients[9] == 0.5 && gradients.back() == 0.5,
              "Workspace recovery after JIT failure");
    }
}
} // namespace

int main() {
    for (auto request : {Backend::scalar, Backend::sse2, Backend::avx2,
                         Backend::avx512, Backend::automatic}) {
        displacementBoundaries(request);
        registerReuse(request);
        replay(request, false);
        replay(request, true);
        recovery(request);
        reverseOverflow(request);
        constants(request);
    }
}
