#include <adjointforge/acceleration.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
constexpr std::size_t rows = 19, failed = 9; // full packs and a tail at every SIMD width
constexpr double guard = -1234567.25;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

struct Guarded {
    Buffer data;
    explicit Guarded(std::size_t size) : data(size + 2, guard) {}
    double* start() { return data.data() + 1; }
    af::BufferView view() { return {start(), data.size() - 2}; }
    af::ConstBufferView read() { return {start(), data.size() - 2}; }
    void reset() { std::fill(data.begin() + 1, data.end() - 1, guard); }

    void verify(const Buffer& expected, std::size_t valid = rows) const {
        check(data.front() == guard && data.back() == guard, "Destination guard overwritten");
        const auto prefix = valid * (expected.size() / rows);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const double actual = data[i + 1];
            if (i < prefix)
                check(actual == expected[i] && std::signbit(actual) == std::signbit(expected[i]),
                      "Incorrect row-major result");
            else check(std::isnan(actual), "Failed batch suffix must be NaN");
        }
    }

    void unchanged(const Buffer& original) const {
        check(std::memcmp(data.data(), original.data(), data.size() * sizeof(double)) == 0,
              "Read-only buffer or guard overwritten");
    }
};

void exercise(std::size_t n, std::size_t m) {
    af::Recorder r;
    const auto dead = n == 127 ? n - 1 : std::size_t{1};
    std::vector<af::Scalar> live;
    auto sum = r.constant(0.25);
    for (std::size_t j = 0; j < n; ++j) {
        const auto x = r.input();
        if (j == dead) continue;
        live.push_back(x);
        sum = sum + x * x;
    }
    if (!n) live = {r.constant(-0.0), r.constant(2.0), r.constant(-3.5)};
    // Descending slots, repeated IDs and a signed-zero passthrough.
    std::vector<af::Scalar> outputs{sum};
    for (std::size_t k = 1; k < m; ++k)
        outputs.push_back(live[(m - 1 - k) % live.size()]);
    if (m > 2) outputs[m / 2] = sum;
    const auto f = r.finalize(outputs);
    auto scalar = f.createWorkspace();
    Guarded inputs(rows * n), values(rows * m), seeds(rows * m), gradients(rows * n);
    for (std::size_t i = 0; i < rows * n; ++i)
        inputs.start()[i] = (static_cast<double>(i) - 13.0) / 32.0;
    for (std::size_t i = 0; i < rows * m; ++i)
        seeds.start()[i] = (static_cast<double>(i % 23) - 11.0) / 8.0;
    if (n) inputs.start()[0] = -0.0;
    const auto original = inputs.data, weights = seeds.data;
    const af::BatchView batch{rows, inputs.read(), values.view()};
    Buffer expected(rows * m), selected(rows * n), weighted(rows * n);
    const af::BatchView reference{rows, inputs.read(), {expected.data(), expected.size()}};
    af::evaluateBatch(f, scalar, reference, {selected.data(), selected.size()});
    af::evaluateBatchVjp(f, scalar, reference, seeds.read(), {weighted.data(), weighted.size()});

    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                        af::Backend::avx512, af::Backend::automatic}) {
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            // Unavailable targets exercise their portable fallback.
            const af::Accelerator a(f, target, mode);
            auto scratch = a.createWorkspace();
            auto reset = [&] { values.reset(); gradients.reset(); };
            auto vjp = [&] { a.evaluateVjp(scratch, batch, seeds.read(), gradients.view()); };
            try {
                reset();
                a.evaluate(scratch, batch);
                values.verify(expected);
                reset();
                a.evaluate(scratch, batch, gradients.view());
                values.verify(expected);
                gradients.verify(selected);
                if (dead < n) {
                    // Keep the NaN in a single unused column of a full SIMD block.
                    reset();
                    auto& slot = inputs.start()[failed * n + dead];
                    const double saved = slot;
                    slot = std::numeric_limits<double>::quiet_NaN();
                    try {
                        vjp();
                        throw std::runtime_error("Unused NaN input accepted");
                    } catch (const std::domain_error&) {}
                    slot = saved;
                    values.verify(expected, failed);
                    gradients.verify(weighted, failed);
                }
                reset();
                vjp();
                values.verify(expected);
                gradients.verify(weighted);
                inputs.unchanged(original);
                seeds.unchanged(weights);
            } catch (...) {
                std::cerr << n << " inputs, " << m << " outputs, " << af::backendName(target)
                          << (a.compiled() ? " JIT" : " interpreted") << '\n';
                throw;
            }
        }
    }
}
} // namespace

int main() {
    for (std::size_t n : {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127})
        exercise(n, n ? n : 17);
    exercise(1, 127);
    exercise(3, 64);
    exercise(64, 3);
    exercise(127, 1);
}
