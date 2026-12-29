#include <adjointforge/reduction.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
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
    throw std::runtime_error("Missing aggregation error");
}

constexpr Size groups = 7, fields = 17;
const Vec levels{-4.0, -0.5, -0.0, 0.0, 1.0, 1.0, 2.5, 6.0};

af::Aggregation layout() {
    af::Aggregation f;
    check(f.size() == 0 && f.addSum(1) == 0 && f.addPositivePart(1) == 1 &&
          f.addSquare(1) == 2 && f.addProduct(0, 1) == 3 && f.addSquaredProduct(1, 0) == 4 &&
          f.addCumulativeCounts(1, levels) == 5 && f.addSum(2) == 13 &&
          f.addCumulativeCounts(0, {-0.25, 1.25}) == 14 && f.addProduct(2, 2) == 16 &&
          f.size() == fields, "Aggregation offsets");
    return f;
}

void scenario(Size i, double* dest) {
    dest[0] = (static_cast<double>(i%37)-18.0)*0.5;
    dest[1] = (static_cast<double>(i%13)-6.0)*0.25;
}

struct Totals {
    std::array<double, fields> sums{};
    std::array<double, 2> gradients{};
    std::array<double, groups*fields> partial{};
    std::array<double, groups*2> risk{};

    af::ReductionResult buffers() {
        return {{sums.data(), fields}, {gradients.data(), 2},
                {partial.data(), groups*fields}, {risk.data(), groups*2}};
    }
    bool operator==(const Totals& other) const {
        return sums == other.sums && gradients == other.gradients &&
               partial == other.partial && risk == other.risk;
    }
};

// Evaluate every indicator separately. Include duplicate thresholds,
// negative values, exact ties and values outside the threshold range.
Totals direct(Size rows, const double* x, const Vec& z) {
    Totals out;
    for (Size g = 0; g < groups; ++g) {
        auto* s = out.partial.data() + g*fields;
        auto* d = out.risk.data() + g*2;
        for (Size i = g*rows/groups; i < (g+1)*rows/groups; ++i) {
            const double pv = z[2*i] + x[0], df = z[2*i+1]*x[1];
            s[0] += pv;
            s[1] += (std::max)(0.0, pv);
            s[2] += pv*pv;
            s[3] += df*pv;
            s[4] += (df*pv)*(df*pv);
            for (Size b = 0; b < levels.size(); ++b) s[5+b] += pv <= levels[b] ? 1 : 0;
            s[13] += pv;
            s[14] += df <= -0.25 ? 1 : 0;
            s[15] += df <= 1.25 ? 1 : 0;
            s[16] += pv*pv;
            if (pv > 0) {
                d[0] += df;
                d[1] += z[2*i+1]*pv;
            }
        }
        for (Size j = 0; j < fields; ++j) out.sums[j] += s[j];
        for (Size j = 0; j < 2; ++j) out.gradients[j] += d[j];
    }
    return out;
}

void exercise(af::Backend backend, af::Compilation mode) {
    af::Recorder r;
    const auto a = r.input(), b = r.input();
    const auto pv = r.input()+a;
    const auto df = r.input()*b;
    const auto risk = df*af::select(pv > 0.0, pv, 0.0);
    const af::Accelerator plan(r.finalize({df, pv, pv, risk}), backend, mode);
    auto fieldsToSum = layout();
    af::LoopReducer many(plan, 2, {groups, 3, 3}, fieldsToSum);
    fieldsToSum.addSum(0);
    af::LoopReducer one(plan, 2, {groups, 1, 3}, layout());
    af::LoopReducer values(plan, 2, {groups, 2}, layout());
    check(many.sumCount() == fields && many.gradientCount() == 2, "Owned field list");
    for (Size n : {0u, 4u, 56u, 71u, 617u, 9u}) {
        const double x[] = {n%2 == 0 ? 0.0 : -0.5, 1.0};
        Vec z(2*n);
        for (Size i = 0; i < n; ++i) scenario(i, z.data()+2*i);
        const auto expected = direct(n, x, z);
        Totals actual;
        actual.partial.fill(-1);
        many.reduce(n, {x, 2}, {z.data(), z.size()}, actual.buffers());
        check(actual == expected, "Compact aggregation or selected gradient");
        actual.sums.fill(-1);
        one.reduceGenerated(n, {x, 2}, [](Size first, Size count, af::BufferView tile) {
            for (Size j = 0; j < count; ++j) scenario(first+j, tile.data+2*j);
        }, actual.buffers());
        check(actual == expected, "Generated compact fields");
        actual.sums.fill(-1);
        values.reduce(n, {x, 2}, {z.data(), z.size()}, {{actual.sums.data(), fields}});
        check(actual.sums == expected.sums, "Values-only field sums");
    }
    // A selected graph output can be absent from a single-field layout.
    af::Aggregation justPv;
    justPv.addSum(2);
    af::LoopReducer selected(plan, 2, {1, 1, 3}, justPv);
    const double input[] = {2, 3}, row[] = {0, 4};
    double sum = 0, gradient[2]{};
    selected.reduce(1, {input, 2}, {row, 2}, {{&sum, 1}, {gradient, 2}});
    check(sum == 2 && gradient[0] == 12 && gradient[1] == 8, "Graph output selection");
}

void boundaries() {
    af::Recorder r;
    const auto x = r.input();
    const af::Accelerator a(r.finalize(x));
    const auto huge = (std::numeric_limits<double>::max)();
    const auto tiny = (std::numeric_limits<double>::min)();
    std::vector<Vec> grids{{0.25}, levels, {-huge, -10, -1, 0, 0, 1, 25, huge},
                           {-tiny, 0, tiny, 2*tiny, 3*tiny, 4*tiny, 5*tiny, 6*tiny},
                           {0, 1, 2, 3.125, 4, 5, 6, 7.25, 8}, Vec(10, -1.0)};
    for (double offset : {-16852343.125, 0.1, 1.e12}) {
        Vec grid;
        for (Size k = 0; k < 41; ++k)
            grid.push_back(offset + 25000.125*static_cast<double>(k)/40.0);
        grids.push_back(grid);
    }
    for (const auto& grid : grids) {
        af::Aggregation f;
        f.addCumulativeCounts(0, grid);
        af::LoopReducer reducer(a, 0, {3, 2}, f);
        Vec samples{-huge, -1.0, -0.0, 0.0, 1.0, huge};
        for (double value : grid) {
            samples.push_back(std::nextafter(value, -huge));
            samples.push_back(value);
            samples.push_back(std::nextafter(value, huge));
        }
        Vec sums(grid.size());
        reducer.reduce(samples.size(), {}, {samples.data(), samples.size()}, {{sums.data(), sums.size()}});
        for (Size j = 0; j < grid.size(); ++j) {
            const auto count = std::count_if(samples.begin(), samples.end(),
                                             [&](double v) { return v <= grid[j]; });
            check(sums[j] == static_cast<double>(count), "Incorrect cumulative count near boundary");
        }
    }
}

void errors() {
    const auto huge = (std::numeric_limits<double>::max)();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    af::Recorder recorder;
    const auto a = recorder.input(), b = recorder.input();
    const af::Accelerator plan(recorder.finalize({b, a}));
    af::Aggregation stats;
    using Invalid = std::invalid_argument;
    expect<Invalid>([&]{ af::LoopReducer bad(plan, 0, {}, stats); });
    expect<Invalid>([&]{ stats.addCumulativeCounts(0, {}); });
    expect<Invalid>([&]{ stats.addCumulativeCounts(0, {3, 2}); });
    expect<Invalid>([&]{ stats.addCumulativeCounts(0, {nan}); });
    expect<Invalid>([&]{ stats.addCumulativeCounts(1, {0, std::numeric_limits<double>::infinity()}); });
    check(stats.size() == 0, "Invalid thresholds mutated the layout");
    stats.addProduct(1, 2);
    expect<std::out_of_range>([&]{ af::LoopReducer bad(plan, 1, {}, stats); });
    stats = layout();
    expect<std::out_of_range>([&]{ af::LoopReducer bad(plan, 1, {}, stats); });
    for (int k = 0; k < 3; ++k) {
        af::Aggregation f;
        f.addCumulativeCounts(0, {0, 1});
        if (k == 0) f.addSquare(1);
        if (k == 1) f.addProduct(1, 0);
        if (k == 2) f.addSquaredProduct(1, 0);
        af::LoopReducer reduce(plan, 1, {2, 2, 1}, f);
        double x = k == 2 ? 1.e150 : huge;
        Vec z(19, k == 2 ? 1.e5 : 2);
        Vec dest(4, -7);
        const af::ReductionResult out{{dest.data(), 3}, {dest.data()+3, 1}};
        expect<std::overflow_error>([&]{ reduce.reduce(z.size(), {&x, 1}, {z.data(), z.size()}, out); });
        check(dest == Vec(4, -7), "Statistics overflow escaped");
        if constexpr (sizeof(Size) > 4) {
            bool called = false;
            expect<std::length_error>([&]{
                reduce.reduceGenerated((std::numeric_limits<Size>::max)(), {&x, 1},
                    [&](Size, Size, af::BufferView) { called = true; }, out);
            });
            check(!called, "Inexact count reached callback");
        }
        x = 1;
        z.assign(19, 1.0);
        reduce.reduce(z.size(), {&x, 1}, {z.data(), z.size()}, out);
        check(dest == Vec{0, 19, 19, 19}, "Reuse after statistic overflow");
    }
}
} // namespace

int main() try {
    errors();
    boundaries();
    for (auto backend : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(backend)) continue;
        exercise(backend, af::Compilation::interpret);
        exercise(backend, af::Compilation::jit);
        std::cout << "Checked " << af::backendName(backend) << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
