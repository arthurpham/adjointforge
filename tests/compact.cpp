#include <adjointforge/compact.hpp>
#include <adjointforge/batch.hpp>
#include <algorithm>
#include <cmath>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Invalid = std::invalid_argument;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected compact plan exception");
}

void same(double actual, double expected) {
    check(actual == expected && std::signbit(actual) == std::signbit(expected),
          "Value differs from scalar replay");
}

void reuse() {
    af::Recorder r;
    const auto x = r.input();
    auto v = af::fma(x, x, x);
    for (int i = 0; i < 1024; ++i) v = -v;
    // The FMA consumes a single slot three times. Its result and the long
    // unary chain can all reuse that slot unless x itself is an output.
    for (bool keep : {false, true}) {
        const auto f = r.finalize({v, keep ? x : v, v});
        const af::ValuePlan plan(f);
        check(plan.workspaceBytes() == (keep ? 2u : 1u) * sizeof(double), "Last-use reuse");
        check(plan.mappingBytes() == f.nodeCount(), "Mapping width depends on live slots");
        auto w = plan.createWorkspace();
        Buffer out(3);
        plan.evaluate(w, {3.0}, out);
        check(out == Buffer{12, keep ? 3.0 : 12.0, 12}, "Repeated FMA operand or output");
    }
}

void mapping(std::size_t n) {
    // Even when only the first and last inputs reach the result, every
    // input has an entry slot. Read the highest slot twice to catch wrap.
    af::Recorder r;
    const auto first = r.input();
    auto last = first;
    for (std::size_t i = 1; i < n; ++i) last = r.input();
    const auto f = r.finalize({last, first, last});
    const af::ValuePlan plan(f);
    const auto bytes = n <= 256 ? 1u : n <= 65536 ? 2u : 4u;
    check(plan.workspaceBytes() == n * sizeof(double), "Incorrect entry slot count");
    check(plan.mappingBytes() == bytes * f.nodeCount(), "Incorrect adaptive mapping size");
    auto w = plan.createWorkspace();
    Buffer input(n), output(3);
    input.front() = -2.0;
    input.back() = 7.0;
    plan.evaluate(w, input, output);
    check(output == Buffer{7, -2, 7}, "Wide slot index truncated");
}

af::Function model() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), z = r.input();
    const auto u = af::select(x < y, af::fma(x, x, y), af::fma(y, x, y));
    const auto v = af::fma(u, u, u);
    const auto p = af::pow(-af::abs(x) - 1.0, 2.0);
    const auto q = af::pow(1.0 + x*x, y);
    const auto result = af::hypot(v, z) / (q + p) - af::log1p(af::abs(y));
    return r.finalize({z, result, u, v, x, result, -0.0, af::atan2(z, -1.0), q, p});
}

void replay() {
    const auto f = model();
    const af::ValuePlan plan(f);
    auto run = [&](double offset) {
        auto w = plan.createWorkspace();
        auto scalar = f.createWorkspace(af::WorkspaceMode::valuesOnly);
        Buffer inputs{offset, 2, -0.0, 2, -1, 0.0, 1, 1, 3.5, -2, offset, -1};
        Buffer actual(4 * f.outputCount()), expected(actual.size()), one(f.outputCount());
        for (int pass = 0; pass < 24; ++pass) {
            inputs[0] += 0.125;
            af::evaluateBatch(f, scalar, inputs, 4, expected);
            plan.evaluateBatch(w, inputs, 4, actual);
            for (std::size_t i = 0; i < actual.size(); ++i) same(actual[i], expected[i]);
            plan.evaluate(w, {inputs[0], inputs[1], inputs[2]}, one);
            for (std::size_t k = 0; k < one.size(); ++k) same(one[k], expected[k]);
        }
    };
    auto task = std::async(std::launch::async, run, -1.0);
    run(0.5);
    task.get();
}

void preflight() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const af::ValuePlan plan(r.finalize({x*y, x+y}));
    auto old = plan.createWorkspace();
    auto w = std::move(old);
    auto foreign = af::ValuePlan(r.finalize({x-y, x*y})).createWorkspace();
    Buffer in{3, 4}, out{13, 14}, wrong{5};
    rejects<Invalid>([&] { plan.evaluate(old, in, out); });
    rejects<Invalid>([&] { plan.evaluateBatch(foreign, in, 1, out); });
    rejects<Invalid>([&] { plan.evaluate(w, wrong, out); });
    rejects<Invalid>([&] { plan.evaluate(w, in, wrong); });
    rejects<Invalid>([&] { plan.evaluate(w, in, in); });
    rejects<Invalid>([&] { plan.evaluateBatch(w, in, 1, in); });
    rejects<Invalid>([&] { plan.evaluateBatch(w, in, 2, out); });
    check(in == Buffer{3, 4} && out == Buffer{13, 14} && wrong == Buffer{5},
          "Vector preflight changed caller buffers");

    Buffer storage{99, 3, 4, 5, 6, 11, 12, 13, 14, 99};
    const auto before = storage;
    double* a = storage.data() + 1;
    double* b = a + 4;
    auto raw = [&](af::BatchView view) { plan.evaluateBatch(w, view); };
    raw({0, {}, {}});
    rejects<Invalid>([&] { raw({2, {a, 4}, {b-1, 4}}); });
    rejects<Invalid>([&] { raw({2, {b-1, 4}, {a, 4}}); });
    rejects<Invalid>([&] { raw({2, {nullptr, 4}, {b, 4}}); });
    rejects<Invalid>([&] { raw({2, {a, 4}, {nullptr, 4}}); });
    rejects<Invalid>([&] { raw({2, {a, 3}, {b, 4}}); });
    rejects<Invalid>([&] { raw({2, {a, 4}, {b, 3}}); });
    const auto huge = (std::numeric_limits<std::size_t>::max)() / 2 + 1;
    rejects<std::length_error>([&] { raw({huge, {}, {}}); });
    check(storage == before, "View preflight changed caller buffers");
    raw({2, {a, 4}, {b, 4}});
    check(storage == Buffer{99, 3, 4, 5, 6, 12, 7, 30, 11, 99}, "Adjacent raw views");
}

void failures() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    (void)r.input();
    const auto result = af::select(x > 0.0, x*x, af::sqrt(y));
    const af::ValuePlan plan(r.finalize({x, result, result}));
    auto w = plan.createWorkspace();
    const Buffer good{2, 4, 0}, expected{2, 4, 4};
    auto fail = [&](const Buffer& bad, bool overflow) {
        auto expect = [&](auto call) {
            if (overflow) rejects<std::overflow_error>(call);
            else rejects<std::domain_error>(call);
        };
        Buffer one(3, 42);
        expect([&] { plan.evaluate(w, bad, one); });
        for (double value : one) check(std::isnan(value), "Partial single result");
        plan.evaluate(w, good, one);
        check(one == expected, "Single replay recovery");

        Buffer inputs{2, 4, 0, -1, 9, 0, 2, 4, 0, 2, 4, 0}, out(12, 42);
        std::copy(bad.begin(), bad.end(), inputs.begin() + 6);
        for (bool raw : {false, true}) {
            std::fill(out.begin(), out.end(), 42);
            expect([&] {
                if (raw) plan.evaluateBatch(w, af::BatchView{4, {inputs.data(), 12}, {out.data(), 12}});
                else plan.evaluateBatch(w, inputs, 4, out);
            });
            check(Buffer(out.begin(), out.begin() + 6) == Buffer{2, 4, 4, -1, 3, 3},
                  "Lost valid batch prefix");
            for (std::size_t k = 6; k < out.size(); ++k)
                check(std::isnan(out[k]), "Stale failed batch suffix");
        }
        std::copy(good.begin(), good.end(), inputs.begin() + 6);
        plan.evaluateBatch(w, inputs, 4, out);
        check(out == Buffer{2, 4, 4, -1, 3, 3, 2, 4, 4, 2, 4, 4}, "Batch recovery");
    };
    fail({2, -1, 0}, false); // Unselected sqrt still runs.
    fail({2, 4, std::numeric_limits<double>::quiet_NaN()}, false); // Unused input.
    fail({std::numeric_limits<double>::infinity(), 4, 0}, false);
    fail({1e200, 4, 0}, true);
}

void constants() {
    af::Recorder r;
    const auto c = r.constant(-0.0);
    const af::ValuePlan plan(r.finalize({c, 7.5, c}));
    auto w = plan.createWorkspace();
    Buffer one(3), out(12);
    plan.evaluate(w, {}, one);
    plan.evaluateBatch(w, af::BatchView{4, {}, {out.data(), out.size()}});
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto expected = i % 3 == 1 ? 7.5 : -0.0;
        same(out[i], expected);
        same(one[i % 3], expected);
    }
}
} // namespace

int main() {
    reuse();
    for (std::size_t n : {255, 256, 257, 65535, 65536, 65537}) mapping(n);
    replay();
    preflight();
    failures();
    constants();
}
