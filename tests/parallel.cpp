#include <adjointforge/parallel.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace af = adjointforge;

namespace {
using Buffer = std::vector<double>;
constexpr double untouched = -123456789.0;
constexpr unsigned valuesOnly = 3;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a parallel evaluation error");
}

af::Accelerator model(af::Backend backend, af::Compilation mode) {
    af::Recorder recorder;
    auto x = recorder.input();
    auto y = recorder.input();
    // Different input and output strides expose incorrect partition offsets.
    auto f = recorder.finalize({x * y + 1.0, sqrt(x) + y * y, af::select(x >= y, x, y)});
    return af::Accelerator(f, backend, mode);
}

// All valid inputs are small integers, with exact square roots and gradients.
struct Batch {
    Buffer input, values, gradients;
    explicit Batch(std::size_t rows, int offset = 0)
        : input(2 * rows), values(3 * rows, untouched), gradients(2 * rows, untouched) {
        for (std::size_t i = 0; i < rows; ++i) {
            input[2 * i] = 4;
            input[2 * i + 1] = static_cast<double>(i) + offset;
        }
    }

    void verify(std::size_t validRows, unsigned output) const {
        for (std::size_t i = 0; i < validRows; ++i) {
            const double x = input[2 * i], y = input[2 * i + 1];
            if (values[3 * i] != x * y + 1.0 ||
                values[3 * i + 1] != std::sqrt(x) + y * y ||
                values[3 * i + 2] != (x >= y ? x : y))
                throw std::runtime_error("Wrong values at row " + std::to_string(i));
            if (output == valuesOnly) continue;
            const double dx = output == 0 ? y : output == 1 ? 0.25 : double(x >= y);
            const double dy = output == 0 ? x : output == 1 ? 2 * y : double(x < y);
            if (gradients[2 * i] != dx || gradients[2 * i + 1] != dy)
                throw std::runtime_error("Wrong gradient at row " + std::to_string(i));
        }
        for (std::size_t i = 3 * validRows; i < values.size(); ++i)
            check(std::isnan(values[i]), "Stale value after failed row");
        if (output == valuesOnly) {
            for (double d : gradients)
                check(d == untouched, "Values-only call wrote gradients");
        } else {
            for (std::size_t i = 2 * validRows; i < gradients.size(); ++i)
                check(std::isnan(gradients[i]), "Stale gradient after failed row");
        }
    }
};

void replay(af::ParallelEvaluator& pool, int offset) {
    for (std::size_t rows : {0u, 1u, 2u, 7u, 24u, 25u, 137u, 513u, 3u, 0u}) {
        Batch b(rows, offset);
        for (unsigned output : {2u, valuesOnly, 1u, 0u}) {
            std::fill(b.values.begin(), b.values.end(), untouched);
            std::fill(b.gradients.begin(), b.gradients.end(), untouched);
            if (output == valuesOnly) pool.evaluate(b.input, rows, b.values);
            else pool.evaluate(b.input, rows, b.values, &b.gradients, output);
            b.verify(rows, output);
        }
    }
}

void failures() {
    // The recorder, function, and original accelerator are already destroyed
    // by the time the first evaluation starts.
    af::ParallelEvaluator pool(model(af::Backend::automatic, af::Compilation::jit), 4);
    constexpr std::size_t rows = 4099;
    Batch b(rows);
    auto reverse = [&] { pool.evaluate(b.input, rows, b.values, &b.gradients, 1); };
    for (std::size_t first : {0u, 999u, 2041u, 4098u}) {
        const auto later = first + 45;
        // A zero input is legal in forward and singular only for output 1.
        b.input[2 * first] = 0.0;
        pool.evaluate(b.input, rows, b.values, &b.gradients);
        b.verify(rows, 0);
        if (later < rows) b.input[2 * later + 1] = 1e200;
        rejects<std::domain_error>(reverse);
        b.verify(first, 1);

        // Swap which error occurs first. Assert row order independently of
        // which worker completes first, including across partition boundaries.
        b.input[2 * first] = 4;
        b.input[2 * first + 1] = 1e200;
        if (later < rows) {
            b.input[2 * later + 1] = static_cast<double>(later);
            b.input[2 * later] = -1;
        }
        std::fill(b.values.begin(), b.values.end(), untouched);
        std::fill(b.gradients.begin(), b.gradients.end(), untouched);
        rejects<std::overflow_error>([&] { pool.evaluate(b.input, rows, b.values); });
        b.verify(first, valuesOnly);

        b.input[2 * first + 1] = static_cast<double>(first);
        if (later < rows) b.input[2 * later] = 4;
        reverse();
        b.verify(rows, 1);
    }
}

void validation() {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    const af::Accelerator engine(r.finalize({x + y, x * y}));
    rejects<std::invalid_argument>([&] { af::ParallelEvaluator invalid(engine, 0); });
    af::ParallelEvaluator pool(engine, 3);
    Buffer in{3, 5}, out{1, 2}, grad{7, 9}, empty;
    auto invalid = [&](Buffer& inputs, Buffer& values, Buffer& gradients) {
        rejects<std::invalid_argument>([&] { pool.evaluate(inputs, 1, values, &gradients); });
    };
    invalid(in, in, grad);
    invalid(in, out, in);
    invalid(in, out, out);
    invalid(empty, out, grad);
    invalid(in, empty, grad);
    invalid(in, out, empty);
    rejects<std::out_of_range>([&] { pool.evaluate(in, 1, out, &grad, 2); });
    rejects<std::length_error>([&] {
        pool.evaluate(in, (std::numeric_limits<std::size_t>::max)(), out);
    });
    check(in == Buffer{3, 5} && out == Buffer{1, 2} && grad == Buffer{7, 9}, "Preflight writes");
    pool.evaluate(in, 1, out, &grad);
    check(out == Buffer{8, 15} && grad == Buffer{1, 1}, "Recovery after invalid buffers");

    af::Recorder fixed;
    af::ParallelEvaluator constants(af::Accelerator(fixed.finalize({2.0, -3.0})), 2);
    Buffer inputs, values(34), gradients;
    constants.evaluate(inputs, 17, values, &gradients);
    for (std::size_t i = 0; i < 17; ++i)
        check(values[2 * i] == 2 && values[2 * i + 1] == -3, "Constant outputs");
}

void priceOnly() {
    const auto a = model(af::Backend::automatic, af::Compilation::jit);
    constexpr auto mode = af::WorkspaceMode::valuesOnly;
    rejects<std::invalid_argument>([&] { af::ParallelEvaluator invalid(a, 2, mode, 0); });
    af::ParallelEvaluator pool(a, 3, mode, 1);
    auto moved = std::move(pool);
    check(pool.workers() == 0 && moved.workers() == 3, "Moved evaluator");
    Batch b(147);
    rejects<std::logic_error>([&] { pool.evaluate(b.input, 147, b.values); });
    rejects<std::invalid_argument>([&] {
        moved.evaluate(b.input, 147, b.values, &b.gradients);
    });
    check(b.values.front() == untouched && b.values.back() == untouched, "Price-only preflight");
    moved.evaluate(b.input, 147, b.values);
    b.verify(147, valuesOnly);
    af::ParallelEvaluator largeGrain(a, 2, mode, (std::numeric_limits<std::size_t>::max)());
    largeGrain.evaluate(b.input, 147, b.values);
    b.verify(147, valuesOnly);
}

void sharedPlan() {
    const auto engine = model(af::Backend::automatic, af::Compilation::jit);
    af::ParallelEvaluator first(engine, 2), second(engine, 3);
    auto same = std::async(std::launch::async, [&] { replay(second, 57); });
    auto background = std::async(std::launch::async, [&] { replay(first, -10); });
    replay(second, 100);
    background.get();
    same.get();
}
} // namespace

int main() {
    validation();
    priceOnly();
    failures();
    sharedPlan();
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                        af::Backend::avx512, af::Backend::automatic}) {
        if (!af::isAvailable(target)) continue;
        std::cout << "Parallel replay on " << af::backendName(target) << '\n';
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            for (std::size_t count : {1u, 3u}) {
                af::ParallelEvaluator pool(model(target, mode), count, af::WorkspaceMode::valuesAndGradients, 1);
                check(pool.workers() == count, "Worker count must include the caller");
                replay(pool, -4);
            }
        }
    }
}
