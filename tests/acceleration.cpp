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

void packedMath(Backend request, af::Compilation mode) {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    auto f = r.finalize({af::abs(x), (af::max)(x, y), (af::min)(x, y),
                         log1p(x) + log(y) / 3.0, x / y, x + y / y, exp(x) * 2.0});
    const af::Accelerator a(f, request, mode);
    auto scratch = a.createWorkspace();
    auto reference = f.createWorkspace();
    Buffer inputs;
    for (int i = 0; i < 3; ++i)
        inputs.insert(inputs.end(), {-0.0, 0.125, 0.0, 0.25, -0.5, 0.75, 1.0, 1.0,
                                      0.5, 1.25, 2.0, 1.0, -0.75, 0.5, 0.25, 0.25});
    const auto rows = inputs.size() / 2;
    Buffer values(rows * f.outputCount()), expected(values.size());
    Buffer gradient(inputs.size()), derivatives(inputs.size());
    for (std::size_t k = 0; k < f.outputCount(); ++k) {
        af::evaluateBatch(f, reference, inputs, rows, expected, &derivatives, k);
        a.evaluate(scratch, inputs, rows, values, &gradient, k);
        compare(values, expected, "Packed math values");
        compare(gradient, derivatives, "Packed math gradient");
        check(!std::signbit(values[0]), "abs(-0) must return positive zero");
    }

    // One exceptional lane forces the scaled reverse formula. Even an
    // underflowed exponential has a representable derivative at this scale.
    af::Recorder exponent;
    auto z = exponent.input();
    const auto exponential = exponent.finalize(exp(z) * 1e300);
    const af::Accelerator e(exponential, request, mode);
    auto ew = e.createWorkspace();
    auto ordinary = exponential.createWorkspace();
    constexpr std::size_t count = 35;
    Buffer arguments(count, -10.0), prices(count), grads(count);
    Buffer referencePrices(count), referenceGrads(count);
    arguments[2] = -700.0;
    arguments[9] = -800.0;
    arguments[24] = std::nextafter(-700.0, 0.0);
    for (int pass = 0; pass < 3; ++pass) {
        af::evaluateBatch(exponential, ordinary, arguments, count, referencePrices, &referenceGrads);
        e.evaluate(ew, arguments, count, prices, &grads);
        if (pass == 0) check(prices[9] == 0.0 && grads[9] > 0.0, "Scaled exp derivative lost");
        for (std::size_t i = 0; i < count; ++i)
            check(std::abs(grads[i] / referenceGrads[i] - 1.0) < 1e-12, "Scaled exp gradient");
        // Move the exceptional lane and then replay only ordinary values.
        std::fill(arguments.begin(), arguments.end(), -5.0);
        if (pass == 0) arguments[17] = -800.0;
    }
}

void division(Backend request, af::Compilation mode) {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto offset = r.input();
    auto scale = r.input();
    const auto f = r.finalize({(x / y - offset) * scale, x / x});
    const af::Accelerator a(f, request, mode);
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

// Zero seeds must leave earlier sums untouched. Nonzero seeds still
// need scaled division when the quotient or product loses range.
void maskedDivision(Backend request, af::Compilation mode, int terms) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto q = x/y, reciprocal = 0.5/y;
    auto tail = x+y;
    for (int j = 0; j < terms; ++j) tail += y;
    const auto f = r.finalize({q, reciprocal, tail});
    const af::Accelerator plan(f, request, mode);
    auto w = plan.createWorkspace();
    auto scalar = f.createWorkspace();
    constexpr std::size_t rows = 35;
    Buffer in(2*rows), seeds(3*rows), out(seeds.size()), ref(out.size());
    Buffer d(in.size()), expected(d.size());
    for (int pass = 0; pass < 4; ++pass) {
        for (std::size_t j = 0; j < rows; ++j) {
            in[2*j] = j%3 ? 1.25 : -0.5;
            in[2*j+1] = j%3 ? -2.0 : 0.25;
            seeds[3*j] = pass == 1 || j%2 ? -0.0 : -2.0;
            seeds[3*j+1] = pass == 1 || j%2 ? 0.0 : 0.75;
            seeds[3*j+2] = 0.25;
        }
        if (pass == 2) {
            in[0] = 0x1p960;
            in[1] = 0x1p400;
            seeds[0] = 0x1p560;
            in[4] = 0x1p-900;
            in[5] = 0x1p200;
            seeds[6] = 0x1p600;
            seeds[7] = seeds[8] = 0.0;
        }
        af::evaluateBatchVjp(f, scalar, in, rows, ref, seeds, expected);
        plan.evaluateVjp(w, in, rows, out, seeds, d);
        check(out == ref && d == expected, "Masked division pullback");
        for (std::size_t j = 0; j < d.size(); ++j)
            check(std::signbit(d[j]) == std::signbit(expected[j]), "Masked division sign");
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
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            division(request, mode);
            maskedDivision(request, mode, 0);
            maskedDivision(request, mode, 512);
            packedMath(request, mode);
        }
        recovery(request);
        validation(request);
    }
}
