#include <adjointforge/jvp.hpp>
#include <adjointforge/parallel.hpp>
#include <adjointforge/optimize.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Index = std::size_t;
using Invalid = std::invalid_argument;
constexpr auto jit = af::Compilation::jit;
constexpr auto automatic = af::Backend::automatic;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected JVP evaluation error");
}

template<class Test>
void modes(const af::Function& f, Test test) {
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                        af::Backend::avx512, automatic}) {
        for (auto mode : {af::Compilation::interpret, jit}) {
            const af::JvpAccelerator plan(f, target, mode);
            const af::Accelerator first(f, target);
            check(plan.backend() == first.backend() && plan.width() == first.width(),
                  "Unexpected JVP dispatch");
            check(plan.workspaceBytes() > 0 && plan.compiled() == (plan.codeBytes() > 0) &&
                  (!plan.compiledJvp() || plan.compiled()), "Inconsistent JVP metadata");
            if (mode != jit || plan.width() == 1) check(!plan.compiled(), "Unexpected JVP code");
            test(plan);
        }
    }
}

void exercise(const af::Function& f, Index rows, const Buffer& x, const Buffer& d,
              bool relative = false) {
    const auto n = f.inputCount(), m = f.outputCount();
    check(x.size() == rows*n && d.size() == rows*n, "Bad fixture dimensions");
    auto ref = f.createWorkspace();
    Buffer point(n), direction(n), result(m), y(rows*m), t(rows*m);
    for (Index i = 0; i < rows; ++i) {
        for (Index j = 0; j < n; ++j) {
            point[j] = x[i*n+j];
            direction[j] = d[i*n+j];
        }
        ref.setInputs(point);
        f.forward(ref);
        f.jvp(ref, direction, result);
        for (Index k = 0; k < m; ++k) {
            y[i*m+k] = ref.value(k);
            t[i*m+k] = result[k];
        }
    }
    const auto same = [relative](const Buffer& actual, const Buffer& expected) {
        for (Index i = 0; i < expected.size(); ++i) {
            const double scale = std::abs(expected[i]) + (relative ? 0.0 : 1.0);
            check(std::abs(actual[i] - expected[i]) <= 2e-12*scale, "JVP differs from scalar replay");
        }
    };
    modes(f, [&](const af::JvpAccelerator& plan) {
        auto w = plan.createWorkspace();
        Buffer prices(rows*m, missing), tangents(rows*m, missing);
        const auto copy = plan;
        copy.evaluate(w, x, d, rows, prices, tangents);
        same(prices, y);
        same(tangents, t);

        // A second pass must overwrite old tangents even in the final partial group.
        const Buffer zero(d.size(), 0.0);
        std::fill(prices.begin(), prices.end(), missing);
        const af::BatchView batch{rows, {x.data(), x.size()}, {prices.data(), prices.size()}};
        plan.evaluate(w, batch, {zero.data(), zero.size()}, {tangents.data(), tangents.size()});
        same(prices, y);
        check(tangents == Buffer(t.size()), "Stale JVP with zero directions");
    });
}

void wide() {
    af::Recorder r;
    std::vector<af::Scalar> outputs;
    af::Scalar sum = 0.0;
    for (unsigned j = 0; j < 19; ++j) {
        const auto x = r.input();
        if (j == 9) continue;
        sum += static_cast<double>(j+1) * x;
        outputs.push_back(x);
        outputs.push_back(sum*sum - x/7.0);
    }
    outputs.push_back(sum);
    outputs.push_back(sum);
    outputs.push_back(-3.0);
    const auto f = r.finalize(outputs);
    for (Index rows : {1u, 3u, 7u, 8u, 9u, 16u, 23u}) {
        Buffer inputs(rows*19), directions(rows*19);
        for (Index i = 0; i < inputs.size(); ++i) {
            inputs[i] = (static_cast<double>(i%29)-14)/32;
            directions[i] = (static_cast<double>(i%13)-6)/8;
        }
        exercise(f, rows, inputs, directions);
    }
}

void primitives() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), z = r.input();
    const auto a = 1.0 + x*x, b = 0.5*y - z;
    const auto f = r.finalize({
        af::exp(x), af::expm1(y), af::log(a), af::log1p(b*b), af::sqrt(a),
        af::sin(b), af::cos(x), af::tan(y), af::atan(z), af::tanh(x), af::sinh(b), af::cosh(b),
        af::normal_cdf(b), af::normal_pdf(b), af::erf(y), af::erfc(z), af::abs(x),
        af::pow(a, b), af::pow(-a, 2.0), af::atan2(b, a), af::hypot(a, b), b/a, a/a, b-b,
        af::fma(b, a, b), af::fma(a, b, b), af::fma(x, x, x), af::fma(y, z, x), -b, b, b
    });
    Buffer inputs(19*3), directions(inputs.size());
    for (Index i = 0; i < inputs.size(); ++i) {
        inputs[i] = (static_cast<double>(i%17)-8)/16;
        directions[i] = (static_cast<double>(i%11)-5)/4;
    }
    exercise(f, 19, inputs, directions);
    exercise(af::optimize(f), 19, inputs, directions);
}

void specialPaths() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), root = af::sqrt(x);
    const auto guarded = r.finalize({
        af::select(x > 0.0, root, y), af::select(root == y, y, x),
        (af::min)(y, root), (af::max)(y, root), af::select(x > 0.0, 1e200*x, y)
    });
    Buffer inputs, directions, exponents, seeds;
    for (unsigned i = 0; i < 19; ++i) {
        // On zero lanes sqrt is needed only for a comparison or an unchosen
        // arm. The product in the unchosen arm would overflow its tangent.
        inputs.insert(inputs.end(), {i%2 ? 4.0 : 0.0, i%2 ? 3.0 : 0.0});
        directions.insert(directions.end(), {i%2 ? 1.0 : 1e200, -2.0});
        exponents.push_back(i%3 == 0 ? -800.0 : i%3 == 1 ? -700.0 : -699.0);
        seeds.push_back(i%2 ? 1e300 : -1e300);
    }
    exercise(guarded, 19, inputs, directions);
    af::Recorder q;
    const auto u = q.input();
    // exp(-800) rounds to zero but its scaled tangent is representable.
    exercise(q.finalize({af::exp(u), af::expm1(u)}), 19, exponents, seeds, true);
    for (Index i = 0; i < 19; ++i) {
        inputs[2*i] = 1;
        inputs[2*i+1] = -1;
        directions[2*i] = 1e300;
        directions[2*i+1] = 1;
    }
    exercise(r.finalize({af::fma(x,y,x), af::fma(y,x,x)}), 19, inputs, directions, true);
}

void failures() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    (void)r.input();
    const auto f = r.finalize({y, af::sqrt(x), y*y, x+y});
    modes(f, [&](const af::JvpAccelerator& plan) {
        constexpr Index rows = 19;
        auto w = plan.createWorkspace();
        Buffer points(3*rows, 4), directions(3*rows, 2), values(4*rows), t(4*rows);
        const af::BatchView batch{rows, {points.data(), points.size()}, {values.data(), values.size()}};
        auto run = [&](bool raw) {
            if (raw) plan.evaluate(w, batch, {directions.data(), directions.size()}, {t.data(), t.size()});
            else plan.evaluate(w, points, directions, rows, values, t);
        };
        auto fail = [&](Index row, double& slot, double bad, bool raw, bool overflow = false) {
            run(!raw);
            const auto v = values, tangent = t;
            const auto saved = slot;
            slot = bad;
            std::fill(values.begin(), values.end(), -999);
            std::fill(t.begin(), t.end(), -999);
            const auto invalid = [&] { run(raw); };
            if (overflow) rejects<std::overflow_error>(invalid);
            else rejects<std::domain_error>(invalid);
            for (Index j = 0; j < t.size(); ++j)
                check(j < 4*row ? values[j] == v[j] && t[j] == tangent[j]
                                : std::isnan(values[j]) && std::isnan(t[j]), "JVP failure suffix");
            slot = saved;
            run(raw);
            check(values == v && t == tangent, "JVP recovery failed");
        };
        fail(0, points[0], -1, false);
        fail(9, points[3*9+2], missing, true);
        fail(10, directions[3*10+2], std::numeric_limits<double>::infinity(), false);
        fail(11, directions[3*11+1], 1e308, true, true);
        fail(18, points[3*18], 0, true);
        points[3*3] = 0;
        directions[3*3] = 0;
        run(false);
        check(t[4*3+1] == 0, "Zero direction at singular root");
        fail(3, directions[3*3], 1, false);
    });
}

void contracts() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize(x*x);
    const af::JvpAccelerator a(f, automatic, jit);
    if (af::Accelerator(f, automatic, jit).compiled())
        check(a.compiledJvp(), "Arithmetic JVP was not compiled");
    auto old = a.createWorkspace();
    auto w = std::move(old);
    auto other = af::JvpAccelerator(f).createWorkspace();
    constexpr Index n = 19;
    Buffer b(n, 2), y(n, 11), t(n, 12), wrong(n-1, 13);
    rejects<Invalid>([&] { a.evaluate(old, b, b, n, y, t); });
    rejects<Invalid>([&] { a.evaluate(other, b, b, n, y, t); });
    rejects<Invalid>([&] { a.evaluate(w, b, wrong, n, y, t); });
    rejects<Invalid>([&] { a.evaluate(w, b, b, n, y, wrong); });
    rejects<Invalid>([&] { a.evaluate(w, b, b, n, y, b); });
    rejects<Invalid>([&] { a.evaluate(w, b, b, n, t, t); });
    check(y == Buffer(n,11) && t == Buffer(n,12) && b == Buffer(n,2), "Vector preflight writes");

    Buffer storage(8*n+2, 2);
    af::BufferView p[4];
    for (Index i = 0; i < 4; ++i) p[i] = {storage.data()+1+2*i*n, n};
    const auto raw = [&] {
        a.evaluate(w, {n, {p[0].data,n}, p[2]}, {p[1].data,n}, p[3]);
    };
    for (Index i = 2; i < 4; ++i) {
        const auto saved = p[i];
        for (Index j = 0; j < i; ++j) {
            p[i].data = p[j].data + n - 1;
            rejects<Invalid>(raw);
        }
        p[i] = saved;
    }
    rejects<Invalid>([&] { a.evaluate(w, {n, {p[0].data,n}, p[2]}, {nullptr,n}, p[3]); });
    rejects<std::length_error>([&] {
        a.evaluate(w, af::BatchView{(std::numeric_limits<Index>::max)(), {}, {}}, {}, {});
    });
    // The row count fits a single input column, but two output columns
    // would exceed the addressable range. Reject before inspecting buffers.
    const af::JvpAccelerator widePlan(r.finalize({x, x*x}));
    auto wideScratch = widePlan.createWorkspace();
    constexpr auto capacity = static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)())
                              / sizeof(double);
    rejects<std::length_error>([&] {
        widePlan.evaluate(wideScratch, af::BatchView{capacity/2 + 1, {}, {}}, {}, {});
    });
    check(storage == Buffer(storage.size(),2), "Raw preflight writes");
    p[1] = p[0];
    raw();
    for (Index i = 0; i < n; ++i)
        check(p[2].data[i] == 4 && p[3].data[i] == 8, "Shared read-only inputs");
    for (auto v : p) check(v.data[-1] == 2 && v.data[n] == 2, "Overwrote view guard");

    auto replay = [&](double value) {
        auto scratch = a.createWorkspace();
        Buffer z(n, value), prices(n), d(n);
        for (int pass = 0; pass < 12; ++pass) {
            a.evaluate(scratch, z, z, n, prices, d);
            check(prices == Buffer(n, value*value) && d == Buffer(n, 2*value*value),
                  "Concurrent workspace reuse");
        }
    };
    auto concurrent = std::async(std::launch::async, replay, 3.0);
    replay(-4);
    concurrent.get();
}

void parallel() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto f = r.finalize({x*y, af::sqrt(x), y*y});
    const af::JvpAccelerator engine(f, automatic, jit);
    using Pool = af::ParallelJvpEvaluator;
    rejects<Invalid>([&] { Pool p(engine, 0); });
    rejects<Invalid>([&] { Pool p(engine, 2, 0); });
    Pool source(engine, 4, 1);
    Pool pool(std::move(source));
    check(pool.workers() == 4 && !source.workers(), "JVP pool lifetime");
    constexpr Index rows = 1027;
    Buffer inputs(2*rows, 4.0), directions(2*rows, 1.0), values(3*rows), t(3*rows);
    const af::BatchView batch{rows, {inputs.data(), inputs.size()}, {values.data(), values.size()}};
    const af::ConstBufferView d{directions.data(), directions.size()};
    const af::BufferView result{t.data(), t.size()};
    rejects<std::logic_error>([&] { source.evaluate(batch, d, result); });
    rejects<Invalid>([&] { pool.evaluate(inputs, directions, rows, values, values); });
    auto verify = [&](Index valid) {
        for (Index i = 0; i < valid; ++i) {
            check(values[3*i] == 16 && values[3*i+1] == 2 && values[3*i+2] == 16 &&
                  t[3*i] == 8 && t[3*i+1] == 0.25 && t[3*i+2] == 8,
                  "Parallel prefix or tail mismatch");
        }
        for (Index j = valid*3; j < values.size(); ++j)
            check(std::isnan(values[j]) && std::isnan(t[j]), "Parallel JVP suffix");
    };
    for (Index row : {0u, 255u, 256u, 515u, 1026u}) {
        inputs[2*row] = 0.0;
        if (row < 768) directions[2*800+1] = 1e308;
        rejects<std::domain_error>([&] { pool.evaluate(batch, d, result); });
        verify(row);
        inputs[2*row] = 4;
        directions[2*800+1] = 1;
        pool.evaluate(inputs, directions, rows, values, t);
        verify(rows);
    }
    Buffer a(3*rows), b(3*rows);
    auto pending = std::async(std::launch::async, [&] {
        pool.evaluate(inputs, directions, rows, a, b);
    });
    pool.evaluate(batch, d, result);
    pending.get();
    verify(rows);
    check(a == values && b == t, "Concurrent pool callers");
}

void constants() {
    af::Recorder r;
    const auto f = r.finalize({-0.0, 4.0});
    exercise(f, 19, {}, {});
    const af::JvpAccelerator plan(f);
    auto w = plan.createWorkspace();
    Buffer empty, output, t;
    plan.evaluate(w, {}, {}, 0, output, t);
    plan.evaluate(w, af::BatchView{}, {}, {});
    rejects<Invalid>([&] { plan.evaluate(w, empty, empty, 0, t, t); });
    output.resize(38);
    t.resize(38);
    plan.evaluate(w, empty, empty, 19, output, t);
    for (Index i = 0; i < output.size(); i += 2)
        check(output[i] == 0 && std::signbit(output[i]), "Lost signed constant");
}
} // namespace

int main() {
    wide();
    primitives();
    specialPaths();
    failures();
    contracts();
    parallel();
    constants();
}
