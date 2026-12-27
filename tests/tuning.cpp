#include <adjointforge/tuning.hpp>
#include <adjointforge/cache.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
namespace af = adjointforge;
using Vector = std::vector<double>;
using Index = std::size_t;
using Backend = af::Backend;
using Compilation = af::Compilation;
using Mode = af::WorkspaceMode;
constexpr af::TuningOptions jit{Compilation::jit};
constexpr auto largest = (std::numeric_limits<Index>::max)();

void check(bool valid) {
    if (!valid) throw std::runtime_error("Tuning contract");
}

template<class Error, class Call>
void rejects(Call call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Missing tuning exception");
}

template<class Plan>
void verify(const af::TuningResult<Plan>& result, const af::Function& f, Index rows,
            af::TuningOptions options = {}, Mode mode = Mode::valuesAndGradients) {
    const auto& times = result.timings;
    Index index = 0;
    for (const auto backend : {Backend::scalar, Backend::sse2, Backend::avx2, Backend::avx512}) {
        if (!af::isAvailable(backend)) continue;
        for (const auto compilation : {Compilation::interpret, Compilation::jit}) {
            if (compilation == Compilation::jit && options.compilation != compilation) continue;
            const Plan plan(f, backend, compilation);
            if (compilation == Compilation::jit && !plan.compiled()) continue;
            std::uint64_t bytes;
            if constexpr (std::is_same_v<Plan, af::Accelerator>) bytes = plan.workspaceBytes(mode);
            else bytes = plan.workspaceBytes();
            if (plan.width() > rows || bytes > options.maxWorkspaceBytes) continue;
            const auto& entry = times.at(index++);
            check(entry.backend == backend && entry.compilation == compilation &&
                  entry.workspaceBytes == bytes && entry.codeBytes == plan.codeBytes());
            check(entry.repetitions >= 1 && entry.repetitions <= 1024 &&
                  std::isfinite(entry.medianNanoseconds) && entry.medianNanoseconds >= 0);
        }
    }
    check(!times.empty() && index == times.size());
    const auto winner = std::min_element(times.begin(), times.end(), [](const auto& a, const auto& b) {
        return a.medianNanoseconds < b.medianNanoseconds;
    });
    check(result.plan.backend() == winner->backend && result.plan.codeBytes() == winner->codeBytes &&
          result.plan.compiled() == (winner->compilation == Compilation::jit));
}

void scenarios() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto f = r.finalize({x + y, x*x + x*y, x + y});
    constexpr Index rows = 35;
    Vector points(2*rows, 3.0), seeds(3*rows, 1.0), values(3*rows), g(2*rows), h(2*rows);
    const auto automatic = af::Accelerator(f).backend();
    const auto directional = af::tuneJvp(f, points, points, rows, jit);
    verify(directional, f, rows, jit);
    auto work = directional.plan.createWorkspace();
    Vector tangents(3*rows);
    directional.plan.evaluate(work, points, points, rows, values, tangents);
    check(tangents[0] == 6 && tangents[1] == 36 && tangents.back() == 6);
    const auto value = af::tuneValues(f, points, rows);
    verify(value, f, rows, {}, Mode::valuesOnly);
    auto prices = value.plan.createWorkspace(Mode::valuesOnly);
    value.plan.evaluate(prices, points, rows, values);
    check(values[0] == 6 && values[1] == 18 && values.back() == 6);
    const auto first = af::tuneGradient(f, points, rows, 1, jit);
    verify(first, f, rows, jit);
    auto w = first.plan.createWorkspace();
    first.plan.evaluate(w, points, rows, values, &g, 1);
    check(g.front() == 9 && g.back() == 3);
    const auto weighted = af::tuneVjp(f, points, rows, seeds, jit);
    verify(weighted, f, rows, jit);
    auto s = weighted.plan.createWorkspace();
    weighted.plan.evaluateVjp(s, points, rows, values, seeds, g);
    check(g.front() == 11 && g.back() == 5);
    const auto second = af::tuneHvp(f, points, points, rows, 1, jit);
    verify(second, f, rows, jit);
    auto z = second.plan.createWorkspace();
    values.resize(rows);
    second.plan.evaluate(z, points, points, rows, values, g, h, 1);
    check(values.back() == 18 && h.front() == 9 && h.back() == 3);
    const auto matrix = af::tuneHessian(f, {3.0, 3.0}, 1, jit);
    verify(matrix, f, largest, jit); // partial groups are valid for a dense Hessian
    auto mw = matrix.plan.createWorkspace();
    Vector m(4);
    matrix.plan.hessian(mw, {3.0, 4.0}, m, 1);
    check(m == Vector({2, 1, 1, 0}));
    check(af::Accelerator(f).backend() == automatic);
    check(points == Vector(2*rows, 3.0) && seeds == Vector(3*rows, 1.0));
}

void limits() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize(x*x);
    constexpr Index rows = 19;
    const Vector points(rows, 1.0);
    const auto minimum = f.workspaceBytes(Mode::valuesOnly);
    const af::TuningOptions low{Compilation::jit, minimum};
    const auto single = af::tuneValues(f, points, rows, low);
    verify(single, f, rows, low, Mode::valuesOnly);
    check(single.timings.size() == 1);
    rejects<std::length_error>([&] { af::tuneGradient(f, points, rows, 0, low); });
    rejects<std::length_error>([&] { af::tuneHvp(f, points, points, rows, 0, low); });
    rejects<std::length_error>([&] { af::tuneHessian(f, {2.0}, 0, low); });
    const auto cap = af::Accelerator(f, Backend::sse2).workspaceBytes();
    const af::TuningOptions bounded{Compilation::jit, cap};
    verify(af::tuneGradient(f, points, rows, 0, bounded), f, rows, bounded);
    verify(af::tuneHvp(f, {1}, {1}, 1, 0, jit), f, 1, jit);
    verify(af::tuneValues(f, {1, 2, 3}, 3), f, 3, {}, Mode::valuesOnly);

    af::Recorder constant;
    const auto c = constant.finalize(3.0);
    verify(af::tuneGradient(c, {}, rows, 0, jit), c, rows, jit);
    verify(af::tuneHvp(c, {}, {}, rows, 0, jit), c, rows, jit);
    check(af::tuneHessian(c, {}, 0, jit).timings.size() == 1);
    rejects<std::length_error>([&] { af::tuneValues(c, {}, largest); });
}

void mathMode() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize(af::exp(x));
    const auto backend = Backend::automatic;
    const auto mode = Compilation::jit;
    const auto math = af::MathMode::vectorExp;
    af::AcceleratorCache cache(6);
    auto normal = cache.get(f, backend, mode).createWorkspace();
    auto forward = cache.getJvp(f, backend, mode).createWorkspace();
    auto second = cache.getHvp(f, backend, mode).createWorkspace();
    const auto a = cache.get(f, backend, mode, math);
    const auto j = cache.getJvp(f, backend, mode, math);
    const auto h = cache.getHvp(f, backend, mode, math);
    check(cache.stats().entries == 6 && cache.stats().hits == 0);
    check(a.mathMode() == math && j.mathMode() == math && h.mathMode() == math);
    const Vector rates(17, 0.125);
    Vector y(17), t(17), p(17);
    rejects<std::invalid_argument>([&] { a.evaluate(normal, rates, 17, y); });
    rejects<std::invalid_argument>([&] { j.evaluate(forward, rates, rates, 17, y, t); });
    rejects<std::invalid_argument>([&] { h.evaluate(second, rates, rates, 17, y, t, p); });
    auto w = cache.get(f, backend, mode, math).createWorkspace();
    auto d = cache.getJvp(f, backend, mode, math).createWorkspace();
    auto b = cache.getHvp(f, backend, mode, math).createWorkspace();
    a.evaluate(w, rates, 17, y);
    j.evaluate(d, rates, rates, 17, y, t);
    h.evaluate(b, rates, rates, 17, y, t, p);
    check(cache.stats().hits == 3 && std::abs(p[0] - 0.125*std::exp(0.125)) < 1e-14);

    check(af::tuneValues(f, rates, 17, jit).plan.mathMode() == af::MathMode::standard);
    check(af::tuneValues(f, rates, 17, jit, math).plan.mathMode() == math);
    check(af::tuneGradient(f, rates, 17, 0, jit, math).plan.mathMode() == math);
    check(af::tuneVjp(f, rates, 17, rates, jit, math).plan.mathMode() == math);
    check(af::tuneJvp(f, rates, rates, 17, jit, math).plan.mathMode() == math);
    check(af::tuneHvp(f, rates, rates, 17, 0, jit, math).plan.mathMode() == math);
    check(af::tuneHessian(f, {0.25}, 0, jit, math).plan.mathMode() == math);
    rejects<std::invalid_argument>([&] {
        af::tuneValues(f, rates, 17, jit, static_cast<af::MathMode>(99));
    });
}

void invalid() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize({x, af::sqrt(x)});
    rejects<std::invalid_argument>([&] { af::tuneValues(f, {}, 0); });
    rejects<std::invalid_argument>([&] { af::tuneGradient(f, {1}, 2); });
    rejects<std::invalid_argument>([&] { af::tuneVjp(f, {1}, 1, {1}); });
    rejects<std::invalid_argument>([&] { af::tuneHvp(f, {1}, {}, 1); });
    rejects<std::invalid_argument>([&] { af::tuneJvp(f, {1}, {}, 1); });
    rejects<std::invalid_argument>([&] { af::tuneHessian(f, {}); });
    rejects<std::invalid_argument>([&] { af::tuneValues(f, {1}, 1, {static_cast<Compilation>(8)}); });
    rejects<std::out_of_range>([&] { af::tuneGradient(f, {1}, 1, 2); });
    rejects<std::out_of_range>([&] { af::tuneHvp(f, {1}, {1}, 1, 2); });
    rejects<std::length_error>([&] { af::tuneHvp(f, {}, {}, largest); });
    rejects<std::domain_error>([&] { af::tuneValues(f, {1, -1}, 2, jit); });
    rejects<std::domain_error>([&] { af::tuneHvp(f, {0}, {1}, 1, 1, jit); });
    rejects<std::domain_error>([&] {
        af::tuneHvp(f, {1}, {std::numeric_limits<double>::quiet_NaN()}, 1);
    });
    verify(af::tuneGradient(f, Vector(17), 17, 0, jit), f, 17, jit);
}
} // namespace

int main() {
    scenarios();
    mathMode();
    limits();
    invalid();
}
