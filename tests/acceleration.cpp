#include <adjointforge/acceleration.hpp>
#include <adjointforge/batch.hpp>
#include "../examples/option_model.hpp"
#include <cmath>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;

namespace {
using Backend = af::Backend;
using Buffer = std::vector<double>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected accelerated batch error");
}

void compare(const Buffer& actual, const Buffer& reference, const char* name) {
    for (std::size_t i = 0; i < reference.size(); ++i)
        check(std::abs(actual[i] - reference[i]) <= 1e-11 * (1 + std::abs(reference[i])), name);
}

void replay(const af::Function& f, Backend request, const Buffer& inputs, std::size_t rows) {
    const af::Accelerator a(f, request);
    const auto resolved = a.backend();
    check(resolved != Backend::automatic && af::isAvailable(resolved), "Unavailable backend");
    if (request != Backend::automatic)
        check(resolved == (af::isAvailable(request) ? request : Backend::scalar), "Fallback");
    const std::size_t width = resolved == Backend::avx512 ? 8 : resolved == Backend::avx2 ? 4 :
                              resolved == Backend::sse2 ? 2 : 1;
    check(a.width() == width, "Unexpected lane count");

    auto scratch = a.createWorkspace();
    auto w = f.createWorkspace();
    Buffer values(rows * f.outputCount()), reference(values.size());
    Buffer gradients(inputs.size()), expected(inputs.size());
    af::evaluateBatch(f, w, inputs, rows, reference);
    a.evaluate(scratch, inputs, rows, values);
    compare(values, reference, "Values-only replay");
    for (std::size_t i = 0; i < f.outputCount(); ++i) {
        af::evaluateBatch(f, w, inputs, rows, reference, &expected, i);
        a.evaluate(scratch, inputs, rows, values, &gradients, i);
        compare(values, reference, "Forward values");
        compare(gradients, expected, "Reverse derivatives");
    }
}

void scenarios(Backend request) {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    const auto payoff = af::select(x > y, x * y, x - y);
    const auto f = r.finalize({payoff, af::fma(x, y, x), (af::min)(x, y), af::hypot(x, y)});
    Buffer inputs, markets;
    const auto options = option::record();
    for (int i = 0; i < 17; ++i) {
        // Different lanes take different branches, including exact ties.
        inputs.insert(inputs.end(), {double(i % 3 - 1), double(i % 2)});
        markets.insert(markets.end(), {80.0 + 2.5 * i, 100.0, 0.1 + i * 0.01,
                                      -0.02 + i * 0.005, 0.25 + 0.1 * i});
        if (i == 0 || i == 7 || i == 16) {
            const auto rows = static_cast<std::size_t>(i + 1);
            replay(f, request, inputs, rows);
            replay(options, request, markets, rows);
        }
    }
    af::Recorder fixed;
    replay(fixed.finalize({2.0, -3.0}), request, {}, 17);
}

void division(Backend request) {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto offset = r.input();
    auto scale = r.input();
    const auto f = r.finalize({(x / y - offset) * scale, x / x});
    const af::Accelerator a(f, request);
    auto w = a.createWorkspace();
    Buffer inputs;
    // Alternate overflowing intermediate products with underflowed quotients.
    for (int i = 0; i < 9; ++i)
        inputs.insert(inputs.end(), {0x1p960, 0x1p400, 0x1p560, 0x1p560,
                                     0x1p-900, 0x1p200, 0.0, 0x1p600});
    Buffer values(36), gradients(inputs.size());
    a.evaluate(w, inputs, 18, values, &gradients);
    for (std::size_t i = 0; i < 18; ++i) {
        check(values[2 * i] == 0 && values[2 * i + 1] == 1, "Division value");
        check(gradients[4 * i] == (i % 2 ? 0x1p400 : 0x1p160), "Numerator derivative");
        check(gradients[4 * i + 1] == (i % 2 ? -0x1p-700 : -0x1p720), "Denominator derivative");
    }
}

void recovery(Backend request) {
    af::Recorder r;
    auto x = r.input();
    const auto f = r.finalize({x, af::select(x >= 0.0, sqrt(x), x)});
    const af::Accelerator a(f, request);
    auto w = a.createWorkspace();
    Buffer inputs(17, 4), values(34), gradients(17);
    // The failure is inside a full vector, after at least one successful vector.
    for (double bad : {-1.0, 0.0, std::numeric_limits<double>::infinity()}) {
        inputs[9] = bad; // Eager sqrt, singular reverse or nonfinite input.
        rejects<std::domain_error>([&] { a.evaluate(w, inputs, 17, values, &gradients, 1); });
        for (std::size_t i = 0; i < 17; ++i) {
            if (i < 9)
                check(values[2 * i] == 4 && values[2 * i + 1] == 2 && gradients[i] == 0.25,
                      "Lost prefix");
            else
                check(std::isnan(values[2 * i]) && std::isnan(values[2 * i + 1]) &&
                      std::isnan(gradients[i]), "Stale suffix");
        }
        inputs[9] = 4;
        a.evaluate(w, inputs, 17, values, &gradients, 1);
        check(values[19] == 2 && gradients[9] == 0.25 && gradients.back() == 0.25, "Retry");
    }
}

void validation(Backend request) {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    const af::Accelerator a(r.finalize({x, x + y}), request);
    auto w = a.createWorkspace();
    Buffer in{3, 5}, out{1, 2}, grad{7, 9}, empty;
    auto invalid = [&](Buffer& inputs, Buffer& values, Buffer& gradients) {
        rejects<std::invalid_argument>([&] { a.evaluate(w, inputs, 1, values, &gradients); });
    };
    invalid(in, in, grad);
    invalid(in, out, in);
    invalid(in, out, out);
    invalid(empty, out, grad);
    invalid(in, empty, grad);
    invalid(in, out, empty);
    auto other = af::Accelerator(r.finalize({y, x}), request).createWorkspace();
    rejects<std::invalid_argument>([&] { a.evaluate(other, in, 1, out); });
    rejects<std::out_of_range>([&] { a.evaluate(w, in, 1, out, &grad, 2); });
    const auto huge = (std::numeric_limits<std::size_t>::max)() / 2 + 2;
    rejects<std::length_error>([&] { a.evaluate(w, in, huge, out); });
    check(in == Buffer{3, 5} && out == Buffer{1, 2} && grad == Buffer{7, 9}, "Preflight writes");
    Buffer v, g;
    a.evaluate(w, empty, 0, v, &g);
}
} // namespace

int main() {
    for (auto request : {Backend::automatic, Backend::scalar, Backend::sse2,
                         Backend::avx2, Backend::avx512}) {
        std::cout << af::backendName(request) << " available=" << af::isAvailable(request) << '\n';
        scenarios(request);
        division(request);
        recovery(request);
        validation(request);
    }
}
