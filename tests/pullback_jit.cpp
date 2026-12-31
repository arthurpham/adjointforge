#include <adjointforge/acceleration.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
constexpr std::size_t rows = 19, edge = 9; // full packs, then a tail at every width

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void compare(const Buffer& actual, const Buffer& expected) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        check(std::abs(actual[i] - expected[i]) <= 2e-13 * std::abs(expected[i]),
              "Native pullback differs from scalar replay");
}

template<class Error, class F>
void failure(F evaluate, const Buffer& values, const Buffer& gradients,
             const Buffer& expected, const Buffer& reference) {
    try {
        evaluate();
    } catch (const Error&) {
        for (std::size_t i = 0; i < values.size(); ++i)
            check(i < edge * (values.size() / rows) ? values[i] == expected[i] : std::isnan(values[i]),
                  "Incorrect value prefix or suffix");
        for (std::size_t i = 0; i < gradients.size(); ++i)
            check(i < edge * (gradients.size() / rows) ? gradients[i] == reference[i]
                                                      : std::isnan(gradients[i]),
                  "Incorrect gradient prefix or suffix");
        return;
    }
    throw std::runtime_error("Expected numerical failure in packed block");
}

// Each of these graphs has exactly one operation and no native forward region.
void isolated(const af::Function& f, af::Backend backend, double special, double seed,
              bool testOverflow = false) {
    const af::Accelerator a(f, backend, af::Compilation::jit);
    check(a.compiled() && a.codeBytes(), "Missing reverse-only native code");
    auto w = a.createWorkspace();
    auto forward = a.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto scalar = f.createWorkspace();
    Buffer input(rows), seeds(rows), values(rows), expected(rows), gradients(rows), reference(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        input[i] = 0.125 * (1.0 + static_cast<double>(i % 5));
        seeds[i] = i % 3 == 0 ? 0.0 : (i % 2 ? -2.0 : 1.5);
    }
    input[edge] = special;
    seeds[edge] = seed;
    af::evaluateBatchVjp(f, scalar, input, rows, expected, seeds, reference);
    a.evaluate(forward, input, rows, values);
    compare(values, expected);
    auto evaluate = [&] { a.evaluateVjp(w, input, rows, values, seeds, gradients); };
    evaluate();
    compare(values, expected);
    compare(gradients, reference);
    if (testOverflow) {
        const auto valid = gradients;
        const auto prior = values;
        seeds[edge] = (std::numeric_limits<double>::max)();
        failure<std::overflow_error>(evaluate, values, gradients, prior, valid);
        seeds[edge] = seed;
        evaluate();
        compare(values, expected);
        compare(gradients, reference);
    }
}

// A forwarded seed for sqrt, log1p or tan can be overwritten by its
// local derivative, then reused for a deferred input update. Keep the
// input sum through later uses, cancellations and an interpreter boundary.
void compact(af::Backend backend) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    auto total = x;
    for (std::size_t k = 0; k < 360; ++k) {
        const auto root = af::sqrt(x)*0.125;
        const auto spread = af::log1p(x)/2.0;
        const auto adjustment = -af::tan(y);
        const auto discount = af::exp(-af::log(x+1.0))*0.5;
        total = total + root + spread + adjustment + discount;
        if (k%43 == 7) total = af::sin(total);
    }
    const auto f = r.finalize({total, total, y});
    const af::Accelerator plan(f, backend, af::Compilation::jit);
    check(plan.compiled() && plan.mappingBytes(), "Expected compact unary plan");
    auto w = plan.createWorkspace();
    auto scalar = f.createWorkspace();
    Buffer input(rows*2), seeds(rows*3), values(seeds.size()), gradients(input.size());
    Buffer expected(values.size()), reference(gradients.size());
    for (std::size_t i = 0; i < rows; ++i) {
        input[2*i] = (1.0 + static_cast<double>(i%7))/8;
        input[2*i+1] = static_cast<double>(i%9)/16 - 0.25;
        seeds[3*i] = 0.25;
        seeds[3*i+1] = i%3 ? 0.5 : -0.25;
        seeds[3*i+2] = 1.0;
    }
    // Cancel both seeds at a zero root in one block, then return to
    // native execution with a different value in the same workspace.
    for (double special : {0.5, 0.0, 1.0}) {
        input[2*edge] = special;
        af::evaluateBatchVjp(f, scalar, input, rows, expected, seeds, reference);
        plan.evaluateVjp(w, input, rows, values, seeds, gradients);
        compare(values, expected);
        compare(gradients, reference);
    }
}

void mixed(af::Backend backend) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    (void)r.input(); // unused input
    const auto t = af::tan(y);
    const auto total = af::log1p(af::sqrt(x)) + t;
    const auto f = r.finalize({total, t, total});
    const af::Accelerator a(f, backend, af::Compilation::jit);
    check(a.compiled(), "Missing mixed native code");
    auto w = a.createWorkspace();
    auto scalar = f.createWorkspace();
    Buffer input(rows * 3), seeds(rows * 3), values(rows * 3), gradients(rows * 3);
    Buffer expected(values.size()), reference(gradients.size());
    for (std::size_t i = 0; i < rows; ++i) {
        input[3 * i] = 0.125 + static_cast<double>(i);
        input[3 * i + 1] = static_cast<double>(i) / 16.0 - 0.5;
        input[3 * i + 2] = 11.0;
        seeds[3 * i] = 0.5;
        seeds[3 * i + 1] = -1.5;
        seeds[3 * i + 2] = i % 2 ? 0.25 : -0.75;
    }
    input[3 * edge] = -0.0;
    seeds[3 * edge + 2] = -0.5; // duplicate output seeds cancel at the singular root
    auto evaluate = [&] { a.evaluateVjp(w, input, rows, values, seeds, gradients); };
    auto verify = [&] {
        af::evaluateBatchVjp(f, scalar, input, rows, expected, seeds, reference);
        evaluate();
        compare(values, expected);
        compare(gradients, reference);
    };
    verify();
    const auto prior = values;
    const auto valid = gradients;
    seeds[3 * edge + 2] = 0.0;
    failure<std::domain_error>(evaluate, values, gradients, prior, valid);

    // Reuse the same workspace with an unselected singular branch.
    a.evaluate(w, input, rows, values, &gradients, 1);
    af::evaluateBatch(f, scalar, input, rows, expected, &reference, 1);
    compare(values, expected);
    compare(gradients, reference);
    input[3 * edge] = 4.0;
    verify();
}
} // namespace

int main() {
    bool ran = false;
    af::Recorder r;
    const auto x = r.input();
    for (auto backend : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(backend)) continue;
        // A known forward region distinguishes unavailable executable memory
        // from the regression where reverse-only plans were discarded.
        const af::Accelerator probe(r.finalize(x * x), backend, af::Compilation::jit);
        if (!probe.compiled()) return 77;
        isolated(r.finalize(af::log(x)), backend, 0.25, 1.25);
        isolated(r.finalize(af::exp(x)), backend, -800.0, 1e300);
        isolated(r.finalize(af::log1p(x)), backend, std::nextafter(-1.0, 0.0), -0.5, true);
        isolated(r.finalize(af::tan(x)), backend, -1.25, 1.0, true);
        mixed(backend);
        compact(backend);
        ran = true;
    }
    return ran ? 0 : 77;
}
