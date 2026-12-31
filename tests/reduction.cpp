#include <adjointforge/reduction.hpp>
#include <adjointforge/custom.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Vec = std::vector<double>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class Call>
void expect(Call call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Missing exception");
}

af::ConstBufferView read(const Vec& v) { return {v.data(), v.size()}; }
af::BufferView write(Vec& v) { return {v.data(), v.size()}; }

struct Totals {
    Vec y, d, gy, gd;
    Totals(Size m, Size s, Size groups, double initial = 0)
        : y(m, initial), d(s, initial), gy(groups*m, initial), gd(groups*s, initial) {}
    af::ReductionResult buffers() { return {write(y), write(d), write(gy), write(gd)}; }
    bool operator==(const Totals& other) const {
        return y == other.y && d == other.d && gy == other.gy && gd == other.gd;
    }
};

// Independently materialize and fold one group at a time. This also fixes
// which rows use scalar math in a group with an incomplete SIMD block.
Totals reference(const af::Accelerator& a, const Vec& x, const Vec& z, Size n, Size m,
                 Size rows, af::ReductionOptions opts) {
    auto w = a.createWorkspace();
    Totals totals(m, opts.gradientOutput ? x.size() : 0, opts.groups);
    const auto varying = n - x.size();
    for (Size g = 0; g < opts.groups; ++g) {
        const auto first = g*rows / opts.groups;
        const auto count = (g+1)*rows / opts.groups - first;
        Vec batch, y(count*m), d(count*n);
        for (Size i = first; i < first + count; ++i) {
            batch.insert(batch.end(), x.begin(), x.end());
            for (Size j = 0; j < varying; ++j) batch.push_back(z[i*varying+j]);
        }
        a.evaluate(w, batch, count, y, opts.gradientOutput ? &d : nullptr, opts.gradientOutput.value_or(0));
        for (Size i = 0; i < count; ++i) {
            for (Size j = 0; j < m; ++j) totals.gy[g*m+j] += y[i*m+j];
            for (Size j = 0; j < totals.d.size(); ++j)
                totals.gd[g*x.size()+j] += d[i*n+j];
        }
        for (Size j = 0; j < m; ++j) totals.y[j] += totals.gy[g*m+j];
        for (Size j = 0; j < totals.d.size(); ++j) totals.d[j] += totals.gd[g*x.size()+j];
    }
    return totals;
}

af::Function model() {
    af::Recorder r;
    std::vector<af::Scalar> x;
    for (Size i = 0; i < 22; ++i) x.push_back(r.input());
    auto v = x[0];
    for (Size i = 1; i < 21; ++i) v += x[i]*x[21-i];
    auto y = af::select(x[21] > 0, v, v*0.25);
    auto h = af::exp(x[20]) + af::log1p(v*v);
    // Duplicate and out-of-order slots, a constant and a passthrough.
    return r.finalize({y, x[20], h, 5.0, x[0], v, y, h, v, x[3], y+v, y*h, v-h});
}

void compare(const af::Accelerator& plan) {
    constexpr Size rows = 107, n = 22, m = 13;
    for (Size shared : {0u, 3u, 13u, 21u, 22u}) {
        Vec x(shared), z(rows*(n-shared));
        for (Size i = 0; i < x.size(); ++i) x[i] = (static_cast<double>(i) - 7) / 17;
        for (Size i = 0; i < z.size(); ++i) z[i] = (static_cast<double>(i%23) - 11) / 19;
        const af::ReductionOptions opts{5, 3, 11};
        af::LoopReducer reducer(plan, shared, opts);
        check(reducer.groups() == 5 && reducer.workers() == 3 && reducer.sumCount() == m &&
              reducer.gradientCount() == shared, "Reduction shape");
        const auto expected = reference(plan, x, z, n, m, rows, opts);
        Totals actual(m, shared, 5, -1.0);
        reducer.reduce(rows, read(x), read(z), actual.buffers());
        check(actual == expected, "Stored rows or group results");
        std::vector<unsigned> seen(rows);
        auto fill = [&](Size first, Size count, af::BufferView tile) {
            check(count && count <= plan.width() && first <= rows-count, "Generator row interval");
            check(tile.size == count*(n-shared), "Generated tile size");
            for (Size i = 0; i < count; ++i) ++seen[first+i];
            if (tile.size) std::copy_n(z.data()+first*(n-shared), tile.size, tile.data);
        };
        actual = Totals(m, shared, 5, -2.0);
        reducer.reduceGenerated(rows, read(x), fill, actual.buffers());
        check(actual == expected && seen == std::vector<unsigned>(rows, 1), "Generated rows");
        af::LoopReducer serial(plan, shared, {5, 1, 11});
        actual = Totals(m, shared, 5, -3.0);
        serial.reduce(rows, read(x), read(z), actual.buffers());
        check(actual == expected, "Worker-dependent reduction order");
        check(serial.workspaceBytes() == plan.workspaceBytes() +
              sizeof(double)*(shared + (n-shared)*plan.width() + 6*(m+shared)), "Workspace size");
        af::LoopReducer values(plan, shared, {5, 1});
        Totals prices(m, 0, 5);
        values.reduce(rows, read(x), read(z), prices.buffers());
        check(prices.y == expected.y && prices.gy == expected.gy && !values.gradientCount(),
              "Values-only sums");
        check(values.workspaceBytes() < serial.workspaceBytes(), "Values-only allocation");
        reducer.reduce(0, read(x), {}, actual.buffers());
        check(actual == Totals(m, shared, 5), "Empty job did not reset partials");
        if (shared) x[0] += 1;
        reducer.reduce(2, read(x), {z.data(), 2*(n-shared)}, actual.buffers());
        check(actual == reference(plan, x, z, n, m, 2, opts), "Empty groups or stale broadcasts");
    }
}

void limits() {
    const auto largest = (std::numeric_limits<Size>::max)();
    af::Recorder r;
    const auto x = r.input(), z = r.input();
    const af::Accelerator a(r.finalize({x*z, z+x}));
    expect<std::invalid_argument>([&]{ af::LoopReducer bad(a, 3); });
    expect<std::invalid_argument>([&]{ af::LoopReducer bad(a, 0, {0, 0}); });
    expect<std::invalid_argument>([&]{ af::LoopReducer bad(a, 0, {2, 3}); });
    expect<std::out_of_range>([&]{ af::LoopReducer bad(a, 1, {1, 1, 2}); });
    expect<std::length_error>([&]{ af::LoopReducer bad(a, 1, {largest, 1}); });
    af::LoopReducer base(a, 1, {3, 2, 0});
    auto reduce = std::move(base);
    check(reduce.firstRow(largest, 0) == 0 && reduce.firstRow(largest, 1) == largest/3 &&
          reduce.firstRow(largest, 3) == largest && reduce.firstRow(10, 2) == 6,
          "Overflow in group partition");
    expect<std::out_of_range>([&]{ reduce.firstRow(9, 4); });
    Totals result(2, 1, 3, 45.0);
    const auto original = result;
    Vec common{3.0}, data(25, 2.0);
    auto out = result.buffers();
    using Invalid = std::invalid_argument;
    expect<Invalid>([&]{ reduce.reduce(25, {}, read(data), out); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), {}, out); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), {nullptr, 25}, out); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), read(data), {out.sums}); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), read(data), {out.sums, write(common)}); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), read(data), {{data.data()+1, 2}, out.gradients}); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), read(data), {out.sums, {out.sums.data+1, 1}}); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), read(data), {out.sums, out.gradients, out.sums}); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), read(data),
                                              {out.sums, out.gradients, out.groupSums, {out.groupSums.data+3, 3}}); });
    expect<Invalid>([&]{ reduce.reduce(25, read(common), read(data), {{nullptr, 2}, out.gradients}); });
    alignas(double) unsigned char storage[32]{};
    auto* misaligned = reinterpret_cast<double*>(storage + 1);
    expect<Invalid>([&]{ reduce.reduce(25, {misaligned, 1}, read(data), out); });
    expect<std::length_error>([&]{ reduce.reduce(largest, read(common), {}, out); });
    bool called = false;
    expect<Invalid>([&]{ reduce.reduceGenerated(23, read(common),
        [&](Size, Size, af::BufferView) { called = true; }, {}); });
    check(!called, "Invalid buffers invoked generator");
    void (*nullFill)(Size, Size, af::BufferView) = nullptr;
    expect<Invalid>([&]{ reduce.reduceGenerated(23, read(common), nullFill, out); });
    expect<std::domain_error>([&]{ reduce.reduceGenerated(23, read(common),
        [](Size, Size, af::BufferView) {}, out); });
    data.back() = std::numeric_limits<double>::quiet_NaN();
    expect<std::domain_error>([&]{ reduce.reduce(25, read(common), read(data), out); });
    data.back() = 2.0;
    common[0] = std::numeric_limits<double>::infinity();
    expect<std::domain_error>([&]{ reduce.reduce(25, read(common), read(data), out); });
    check(result == original, "Validation or sample failure published results");
    common[0] = 3.0;
    reduce.reduce(25, read(common), read(data), {out.sums, out.gradients});
    check(result.y == Vec{150,125} && result.d == Vec{50} && result.gy == original.gy &&
          result.gd == original.gd, "Optional partial destinations");
}

struct Failure { Size row; };

void longGroups(af::Backend backend) {
    af::Recorder r;
    const auto x = r.input(), z = r.input();
    auto b = z;
    for (Size i = 0; i < 520; ++i) b = b*0.987 + x*z;
    const af::Accelerator plan(r.finalizeAndReset({b, z}), backend, af::Compilation::jit);
    const Size width = plan.width(), groups = 5, rows = groups*(129*width + 1) + 2;
    const Vec market{0.12};
    Vec data(rows);
    for (Size i = 0; i < rows; ++i) data[i] = static_cast<double>(i%173)/173.0 - 0.5;
    af::LoopReducer many(plan, 1, {groups, 4, 0});
    const auto wanted = reference(plan, market, data, 2, 2, rows, {groups, 1, 0});
    Totals actual(2, 1, groups, -123);
    const auto untouched = actual;
    std::vector<Size> edges(groups+1);
    for (Size g = 0; g <= groups; ++g) edges[g] = many.firstRow(rows, g);
    auto next = edges;
    bool fail = true;
    const auto fill = [&](Size first, Size n, af::BufferView tile) {
        const Size g = static_cast<Size>(std::upper_bound(edges.begin(), edges.end(), first) - edges.begin()) - 1;
        // A group can move between workers. Its state is still sequential.
        check(g < groups && first == next[g] && n == (std::min)(width, edges[g+1]-first),
              "Incorrect row order, repeated callback or early scalar tail");
        next[g] += n;
        // All five groups can fail, with the earliest row late in
        // group zero. Four workers must still finish its earlier slices.
        if (fail && first == edges[g] + (groups-1-g)*20*width) throw Failure{first};
        std::copy_n(data.data()+first, n, tile.data);
    };
    try {
        many.reduceGenerated(rows, read(market), fill, actual.buffers());
        throw std::runtime_error("Missed generator failure in long group");
    } catch (const Failure& error) {
        check(error.row == 80*width, "Wrong failure after a group handoff");
    }
    check(actual == untouched, "Published a partial group on failure");
    fail = false;
    next = edges;
    many.reduceGenerated(rows, read(market), fill, actual.buffers());
    check(actual == wanted, "Changed addition order or stale partial after failure");
    for (Size g = 0; g < groups; ++g) check(next[g] == edges[g+1], "Missing generated rows");

    // Larger groups write partials directly. The cumulative prefix sum
    // must run only once, after the last block and any scalar tail.
    af::Aggregation reports;
    reports.addSum(0);
    reports.addPositivePart(0);
    reports.addCumulativeCounts(1, {-0.5,-0.4,-0.3,-0.2,-0.1,-0.05,0,0,0.05,0.1,0.2,0.3,0.4,0.45,0.5});
    af::LoopReducer serial(plan, 1, {groups, 1, 0}, reports);
    af::LoopReducer parallel(plan, 1, {groups, 3, 0}, reports);
    Totals a(reports.size(), 1, groups), binned(reports.size(), 1, groups);
    serial.reduce(rows, read(market), read(data), a.buffers());
    parallel.reduce(rows, read(market), read(data), binned.buffers());
    check(a == binned && binned.y.back() == rows, "Changed cumulative counts or group gradients");
}

void failures(af::Backend backend) {
    af::Recorder r;
    const auto x = r.input(), z = r.input();
    const af::CustomUnary f([](double v) {
        if (v == -2) throw Failure{17};
        return v;
    }, [](double) { return 1.0; });
    const auto mode = af::Compilation::jit;
    const af::Accelerator a(r.finalize(x*f(z)), backend, mode);
    af::LoopReducer reducer(a, 1, {4, 2, 0});
    Vec common{0}, data(64, 1.0);
    Totals result(1, 1, 4, -59);
    const auto original = result;
    const auto maxValue = (std::numeric_limits<double>::max)();
    // A finite primal with overflowing shared gradient within a full block.
    data[2] = data[3] = maxValue;
    expect<std::overflow_error>([&]{ reducer.reduce(64, read(common), read(data), result.buffers()); });
    // Only the ordered final fold overflows.
    data[2] = 1;
    data[35] = maxValue;
    expect<std::overflow_error>([&]{ reducer.reduce(64, read(common), read(data), result.buffers()); });
    data[3] = data[35] = 1;
    data[17] = -2;
    std::vector<unsigned> seen(64);
    expect<Failure>([&]{ reducer.reduceGenerated(64, read(common),
        [&](Size first, Size count, af::BufferView tile) {
            for (Size j = 0; j < count; ++j) {
                ++seen[first+j];
                tile.data[j] = data[first+j];
            }
        }, result.buffers()); });
    check(seen[17] == 1 && *std::max_element(seen.begin(), seen.end()) == 1,
          "Scalar retry regenerated samples");
    try {
        reducer.reduceGenerated(64, read(common),
            [](Size first, Size, af::BufferView) { throw Failure{first}; }, result.buffers());
        throw std::runtime_error("Lost worker failure");
    } catch (const Failure& error) { check(error.row == 0, "Worker exception order"); }
    const af::Accelerator root(r.finalize(af::sqrt(z)*x), backend, mode);
    af::LoopReducer throwing(root, 1, {4, 2, 0});
    expect<std::domain_error>([&]{ throwing.reduce(64, read(common), read(data), result.buffers()); });
    data[17] = 1.0;
    common[0] = maxValue;
    expect<std::overflow_error>([&]{ reducer.reduce(64, read(common), read(data), result.buffers()); });
    check(result == original, "Partial results escaped a failed reduction");
    common[0] = 2.0;
    reducer.reduce(64, read(common), read(data), result.buffers());
    check(result.y[0] == 128 && result.d[0] == 64, "Recovery after worker failure");
}

void constantsAndConcurrency() {
    af::Recorder r;
    const af::Accelerator a(r.finalize({r.constant(3), r.constant(-1)}));
    af::LoopReducer constants(a, 0, {5, 2, 1});
    Totals totals(2, 0, 5);
    constants.reduce(19, {}, {}, totals.buffers());
    check(totals.y == Vec{57, -19}, "Constant model");
    const auto x = r.input(), z = r.input();
    af::LoopReducer shared(af::Accelerator(r.finalize(x*z)), 1, {7, 3, 0});
    std::atomic<bool> ok{true};
    auto run = [&](double value) {
        for (Size trial = 0; trial < 30; ++trial) {
            double sum = 0, gradient = 0;
            const auto count = 501 + trial;
            shared.reduceGenerated(count, {&value, 1},
                [value](Size, Size n, af::BufferView tile) { std::fill_n(tile.data, n, value); },
                {{&sum, 1}, {&gradient, 1}});
            const auto samples = static_cast<double>(count);
            if (sum != value*value*samples || gradient != value*samples) ok = false;
        }
    };
    std::thread other(run, 3.0);
    run(-2.0);
    other.join();
    check(ok, "Concurrent calls reused another call's totals");
}
} // namespace

int main() try {
    limits();
    constantsAndConcurrency();
    const auto f = model();
    for (auto backend : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(backend)) continue;
        failures(backend);
        if (backend != af::Backend::scalar) longGroups(backend);
        compare(af::Accelerator(f, backend));
        compare(af::Accelerator(f, backend, af::Compilation::jit, af::MathMode::vectorMath));
        std::cout << "Checked " << af::backendName(backend) << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
