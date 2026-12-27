#include <adjointforge/hvp.hpp>
#include <algorithm>
#include <array>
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
constexpr std::size_t rows = 19; // two or more full SIMD blocks and a tail

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected HVP exception");
}

void preflight() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize({x*x, x*x*x});
    const af::HvpAccelerator a(f, af::Backend::automatic, af::Compilation::jit);
    auto old = a.createWorkspace();
    auto w = std::move(old);
    const af::HvpAccelerator other(r.finalize({x*x, x*x*x}), af::Backend::automatic,
                                   af::Compilation::jit);
    auto foreign = other.createWorkspace();
    // A one-input function gives every argument the same valid length.
    std::array<Buffer, 5> b;
    for (std::size_t i = 0; i < b.size(); ++i) b[i].assign(rows, 1.0 + static_cast<double>(i));
    const auto before = b;
    std::array<Buffer*, 5> args{&b[0], &b[1], &b[2], &b[3], &b[4]};
    auto call = [&](auto& scratch, const auto& p, std::size_t k = 0) {
        a.evaluate(scratch, *p[0], *p[1], rows, *p[2], *p[3], *p[4], k);
    };
    rejects<Invalid>([&] { call(old, args); });
    rejects<Invalid>([&] { call(foreign, args); });
    rejects<std::out_of_range>([&] { call(w, args, 2); });
    Buffer wrong(rows * f.outputCount(), -42.0); // all-output values are too long
    for (std::size_t i = 0; i < args.size(); ++i) {
        auto bad = args;
        bad[i] = &wrong;
        rejects<Invalid>([&] { call(w, bad); });
        if (i < 2) continue;
        for (std::size_t j = 0; j < i; ++j) {
            bad[i] = args[j];
            rejects<Invalid>([&] { call(w, bad); });
        }
    }
    check(b == before && wrong == Buffer(2 * rows, -42.0), "Vector preflight wrote data");

    // Leave one spare range between buffers. Each partial overlap then
    // intersects just the intended source or destination by one double.
    Buffer storage(10 * rows + 2, 2.0);
    const auto initial = storage;
    std::array<af::BufferView, 5> views;
    for (std::size_t i = 0; i < views.size(); ++i)
        views[i] = {storage.data() + 1 + 2 * i * rows, rows};
    auto raw = [&](const auto& p, std::size_t k = 0) {
        const af::BatchView batch{rows, {p[0].data, p[0].size}, p[2]};
        a.evaluate(w, batch, {p[1].data, p[1].size}, p[3], p[4], k);
    };
    rejects<std::out_of_range>([&] { raw(views, 2); });
    for (std::size_t i = 0; i < views.size(); ++i) {
        auto bad = views;
        bad[i].size = rows - 1;
        rejects<Invalid>([&] { raw(bad); });
        bad[i] = {nullptr, rows};
        rejects<Invalid>([&] { raw(bad); });
        if (i < 2) continue;
        for (std::size_t j = 0; j < i; ++j) {
            bad[i] = {views[j].data + rows - 1, rows};
            rejects<Invalid>([&] { raw(bad); });
        }
    }
    const auto huge = (std::numeric_limits<std::size_t>::max)();
    rejects<std::length_error>([&] {
        a.evaluate(w, af::BatchView{huge, {views[0].data, rows}, views[2]},
                   {views[1].data, rows}, views[3], views[4]);
    });
    check(storage == initial, "View preflight wrote data");
    views[1] = views[0]; // both read-only buffers may be identical
    raw(views, 1);
    for (std::size_t i = 0; i < rows; ++i)
        check(views[2].data[i] == 8 && views[3].data[i] == 12 && views[4].data[i] == 24,
              "Incorrect cubic result");
    for (const auto& range : views)
        check(range.data[-1] == 2 && range.data[rows] == 2, "View guard overwritten");
}

void constants() {
    af::Recorder r;
    const af::HvpAccelerator a(r.finalize({-0.0, 7.0}), af::Backend::automatic, af::Compilation::jit);
    auto w = a.createWorkspace();
    Buffer empty, values(rows), g, hv;
    a.evaluate(w, empty, empty, rows, values, g, hv, 1);
    check(values == Buffer(rows, 7.0), "Constant batch result");
    a.evaluate(w, af::BatchView{rows, {}, {values.data(), rows}}, {}, {}, {});
    for (double v : values) check(v == 0.0 && std::signbit(v), "Lost negative zero");
    a.evaluate(w, af::BatchView{}, {}, {}, {});
    Buffer none;
    a.evaluate(w, empty, empty, 0, none, g, hv);
    rejects<Invalid>([&] { a.evaluate(w, empty, empty, 0, none, g, g); });
}

void prefix(const Buffer& actual, const Buffer& expected, std::size_t good) {
    const auto valid = good * (expected.size() / rows);
    for (std::size_t i = 0; i < expected.size(); ++i)
        check(i < valid ? actual[i] == expected[i] : std::isnan(actual[i]),
              "Expected completed HVP rows followed by NaNs");
}

void failures(const af::HvpAccelerator& a) {
    auto w = a.createWorkspace();
    Buffer x(3 * rows, 4), d(3 * rows, -2), v(rows), g(x.size()), h(x.size());
    for (std::size_t i = 0; i < rows; ++i) {
        x[3*i + 1] = static_cast<double>(i);
        d[3*i + 1] = 0.5 * static_cast<double>(i);
    }
    const af::BatchView batch{rows, {x.data(), x.size()}, {v.data(), v.size()}};
    auto evaluate = [&](std::size_t k, bool raw) {
        if (raw)
            a.evaluate(w, batch, {d.data(), d.size()}, {g.data(), g.size()}, {h.data(), h.size()}, k);
        else a.evaluate(w, x, d, rows, v, g, h, k);
    };
    const auto huge = (std::numeric_limits<std::size_t>::max)() / 3 + 1;
    rejects<std::length_error>([&] { a.evaluate(w, x, d, huge, v, g, h); });
    check(v == Buffer(rows) && g == Buffer(x.size()) && h == g, "Overflow preflight wrote data");

    auto fail = [&](std::size_t row, std::size_t k, double& slot, double bad, bool raw,
                    bool overflow = false) {
        evaluate(k, raw);
        const auto values = v, gradients = g, products = h;
        const double saved = slot;
        slot = bad;
        for (auto dest : {&v, &g, &h}) std::fill(dest->begin(), dest->end(), -999.0);
        auto run = [&] { evaluate(k, raw); };
        if (overflow) rejects<std::overflow_error>(run);
        else rejects<std::domain_error>(run);
        prefix(v, values, row);
        prefix(g, gradients, row);
        prefix(h, products, row);
        slot = saved;
        run();
        check(v == values && g == gradients && h == products, "Failed HVP workspace recovery");
    };
    // Even unused inputs and direction entries must be finite.
    fail(9, 1, x[3*9 + 2], std::numeric_limits<double>::quiet_NaN(), false);
    fail(9, 1, d[3*9 + 2], std::numeric_limits<double>::infinity(), true);
    fail(0, 1, x[0], -1, true);                  // eager evaluation of unselected sqrt
    fail(rows - 1, 2, x[3*(rows - 1)], 0, false); // singular reverse in the scalar tail
    x[3*9] = 0; // x*x has finite primal, gradient and tangent, but 2*dx overflows
    fail(9, 0, d[3*9], 1e308, true, true);
    evaluate(3, false);
    for (double value : v) check(value == 7.0, "Passive output value");
    check(g == Buffer(x.size()) && h == g, "Passive output derivatives");
}

void concurrent(const af::HvpAccelerator& a) {
    auto run = [&](double offset) {
        auto w = a.createWorkspace();
        Buffer x(3 * rows), v(rows), g(x.size()), h(x.size());
        for (int pass = 0; pass < 12; ++pass) {
            for (std::size_t i = 0; i < rows; ++i) {
                x[3*i] = offset + pass;
                x[3*i + 1] = static_cast<double>(i) - pass;
            }
            // For x*x + x*y, the Hessian applied to the point equals the gradient.
            a.evaluate(w, x, x, rows, v, g, h, 1);
            for (std::size_t i = 0; i < rows; ++i) {
                const double u = x[3*i], y = x[3*i + 1];
                check(v[i] == u*u + u*y && g[3*i] == 2*u + y && g[3*i + 1] == u &&
                      g[3*i + 2] == 0, "Concurrent selected-output HVP");
            }
            check(g == h, "Shared input and direction");
        }
    };
    auto task = std::async(std::launch::async, run, 1.0);
    run(30.0);
    task.get();
}
} // namespace

int main() {
    preflight();
    constants();
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    (void)r.input();
    const auto f = r.finalize({x*x, x*x + x*y, af::sqrt(x), 7.0});
    for (auto backend : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                         af::Backend::avx512, af::Backend::automatic}) {
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            const af::HvpAccelerator a(f, backend, mode);
            const auto target = a.backend();
            const auto width = target == af::Backend::scalar ? 1u : target == af::Backend::sse2 ? 2u :
                               target == af::Backend::avx2 ? 4u : 8u;
            check(a.width() == width && a.workspaceBytes() > 0, "Invalid HVP metadata");
            check(a.compiled() == (a.codeBytes() != 0), "Inconsistent HVP code size");
            if (mode == af::Compilation::interpret || target == af::Backend::scalar)
                check(!a.compiled(), "Unexpected HVP native code");
            failures(a);
            if (backend == af::Backend::automatic) concurrent(a);
        }
    }
}
