#include <adjointforge/parallel.hpp>
#include <adjointforge/hvp.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Pool = af::ParallelHvpEvaluator;
using Buffer = std::vector<double>;
using Invalid = std::invalid_argument;
static_assert(!std::is_copy_constructible_v<Pool> && !std::is_copy_assignable_v<Pool>);
static_assert(std::is_nothrow_move_constructible_v<Pool> && std::is_nothrow_move_assignable_v<Pool>);

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a parallel HVP exception");
}

af::HvpAccelerator model(std::size_t n, af::Backend target = af::Backend::automatic,
                         af::Compilation mode = af::Compilation::jit) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    auto extra = r.constant(0.0);
    for (std::size_t i = 2; i < n; ++i) {
        const auto z = r.input();
        extra = extra + z*z;
    }
    const auto f = r.finalize({x*x + x*y + extra, af::sqrt(x) + y*y + extra});
    return af::HvpAccelerator(f, target, mode);
}

struct Batch {
    std::size_t rows, n;
    Buffer x, d, values, g, h;
    Batch(std::size_t count, std::size_t columns, int offset = 0)
        : rows(count), n(columns), x(rows*n), d(rows*n), values(rows), g(rows*n), h(rows*n) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = i % n ? static_cast<double>(i % 31) - 15 + offset : 4;
            d[i] = (static_cast<double>(i % 23) - 11 - offset) / 4;
        }
    }

    void evaluate(Pool& pool, std::size_t output, bool raw) {
        for (auto dest : {&values, &g, &h}) std::fill(dest->begin(), dest->end(), -1234567.0);
        if (raw) {
            const af::BatchView view{rows, {x.data(), x.size()}, {values.data(), values.size()}};
            pool.evaluate(view, {d.data(), d.size()}, {g.data(), g.size()}, {h.data(), h.size()}, output);
        } else pool.evaluate(x, d, rows, values, g, h, output);
    }

    // x is always 4 on successful rows. All reference computations are exact.
    void verify(std::size_t valid, std::size_t output) const {
        for (std::size_t i = 0; i < valid; ++i) {
            const auto j = i*n;
            const double y = x[j+1], dx = d[j], dy = d[j+1];
            double v = output ? 2 + y*y : 16 + 4*y;
            check(g[j] == (output ? 0.25 : 8+y) && g[j+1] == (output ? 2*y : 4),
                  "Wrong selected gradient");
            check(h[j] == (output ? -dx/32 : 2*dx+dy) && h[j+1] == (output ? 2*dy : dx),
                  "Wrong selected product");
            for (std::size_t k = j+2; k < j+n; ++k) {
                v += x[k]*x[k];
                check(g[k] == 2*x[k] && h[k] == 2*d[k], "Wrong HVP row stride");
            }
            check(values[i] == v, "Wrong selected value");
        }
        for (std::size_t i = valid; i < rows; ++i)
            check(std::isnan(values[i]), "Stale value after failed row");
        for (std::size_t i = valid*n; i < g.size(); ++i)
            check(std::isnan(g[i]) && std::isnan(h[i]), "Stale derivatives after failed row");
    }
};

void replay(Pool& pool, std::size_t n, int offset) {
    for (std::size_t rows : {0, 1, 2, 7, 24, 25, 137, 1031, 3}) {
        Batch b(rows, n, offset);
        for (std::size_t output : {1, 0}) {
            b.evaluate(pool, output, output == 1);
            b.verify(rows, output);
        }
    }
}

void failures() {
    // Default grain, four partitions and a scalar tail. Scatter two distinct
    // exceptions around each boundary, leaving other partitions successful.
    constexpr std::size_t rows = 2051, n = 5;
    Pool pool(model(n), 4);
    for (std::size_t first : {0, 497, 1007, 1519, 2050}) {
        const auto later = first + 48;
        Batch a(rows, n);
        a.x[first*n] = 0.0; // singular sqrt reverse
        if (later < rows) a.x[later*n + 1] = 1e200;
        rejects<std::domain_error>([&] { a.evaluate(pool, 1, false); });
        a.verify(first, 1);

        Batch b(rows, n);
        // Keep values, gradients and tangents finite. Only 2*dx overflows.
        b.x[first*n] = b.x[first*n + 1] = 0;
        b.d[first*n] = 1e308;
        if (later < rows) b.x[later*n] = -1;
        rejects<std::overflow_error>([&] { b.evaluate(pool, 0, true); });
        b.verify(first, 0);

        Batch valid(rows, n, -2);
        valid.evaluate(pool, 1, true);
        valid.verify(rows, 1);
    }
    Batch b(rows, n);
    b.d[789*n + 3] = std::numeric_limits<double>::quiet_NaN();
    rejects<std::domain_error>([&] { b.evaluate(pool, 0, false); });
    b.verify(789, 0);
    b.d[789*n + 3] = 1;
    b.evaluate(pool, 0, false);
    b.verify(rows, 0);
}

void contracts() {
    const auto a = model(3);
    rejects<Invalid>([&] { Pool invalid(a, 0); });
    rejects<Invalid>([&] { Pool invalid(a, 2, 0); });
    Pool source(a, 4, 1);
    Pool moved(std::move(source));
    Pool pool(a, 2, 1);
    pool = std::move(moved);
    check(!source.workers() && !moved.workers() && pool.workers() == 4, "Pool move");
    constexpr std::size_t rows = 256, size = 3*rows;
    Batch b(rows, 3);
    rejects<std::logic_error>([&] { b.evaluate(source, 0, true); });
    rejects<std::logic_error>([&] { b.evaluate(moved, 0, false); });
    Buffer wrong(1, 99);
    const auto values = b.values, gradients = b.g, products = b.h;
    rejects<Invalid>([&] { pool.evaluate(b.x, wrong, rows, b.values, b.g, b.h); });
    rejects<Invalid>([&] { pool.evaluate(b.x, b.d, rows, b.values, b.h, b.h); });
    rejects<std::out_of_range>([&] { pool.evaluate(b.x, b.d, rows, b.values, b.g, b.h, 2); });
    rejects<std::length_error>([&] {
        pool.evaluate(b.x, b.d, (std::numeric_limits<std::size_t>::max)(), b.values, b.g, b.h);
    });
    check(values == b.values && gradients == b.g && products == b.h, "Vector preflight writes");

    // Only the first worker's destination overlaps the last worker's buffer.
    // The global ranges must be validated before dispatching any work.
    Buffer storage(10*size + 2, 4.0);
    const auto before = storage;
    std::array<af::BufferView, 5> ranges;
    for (std::size_t i = 0; i < ranges.size(); ++i)
        ranges[i] = {storage.data() + 1 + 2*i*size, i == 2 ? rows : size};
    auto raw = [&](const auto& p) {
        const af::BatchView batch{rows, {p[0].data, p[0].size}, p[2]};
        pool.evaluate(batch, {p[1].data, p[1].size}, p[3], p[4]);
    };
    for (std::size_t i = 2; i < ranges.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            auto overlap = ranges;
            overlap[i].data = ranges[j].data + ranges[j].size - 1;
            rejects<Invalid>([&] { raw(overlap); });
        }
    }
    check(storage == before, "Overlapping raw call changed caller memory");
    b.d = b.x;
    pool.evaluate(b.x, b.x, rows, b.values, b.g, b.h);
    b.verify(rows, 0);
    Pool largeGrain(a, 3, (std::numeric_limits<std::size_t>::max)());
    b.evaluate(largeGrain, 1, true);
    b.verify(rows, 1);
}

void constants() {
    af::Recorder r;
    Pool pool(af::HvpAccelerator(r.finalize({-0.0, 7.5})), 3, 1);
    constexpr std::size_t rows = 131;
    Buffer empty, values(rows), g, h;
    pool.evaluate(empty, empty, rows, values, g, h, 1);
    check(values == Buffer(rows, 7.5), "Zero-input value stride");
    pool.evaluate(af::BatchView{rows, {}, {values.data(), rows}}, {}, {}, {});
    for (double v : values) check(v == 0.0 && std::signbit(v), "Lost signed zero");
}

void concurrent() {
    const auto a = model(17);
    Pool one(a, 3, 1), two(a, 2, 1);
    auto shared = std::async(std::launch::async, [&] { replay(one, 17, -10); });
    auto independent = std::async(std::launch::async, [&] { replay(two, 17, 7); });
    replay(one, 17, 15);
    shared.get();
    independent.get();
}
} // namespace

int main() {
    contracts();
    constants();
    failures();
    concurrent();
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                        af::Backend::avx512, af::Backend::automatic}) {
        if (!af::isAvailable(target)) continue;
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            Pool single(model(2, target, mode), 1);
            Pool parallel(model(5, target, mode), 3, 1);
            check(single.workers() == 1 && parallel.workers() == 3, "Worker count");
            replay(single, 2, 0);
            replay(parallel, 5, 3);
        }
    }
}
