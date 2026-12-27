#include <adjointforge/hvp.hpp>
#include <adjointforge/jvp.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Index = std::size_t;
constexpr auto packed = af::MathMode::vectorExp;
constexpr auto standard = af::MathMode::standard;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

// For positive finite doubles the representation is ordered by magnitude.
std::uint64_t bits(double x) {
    std::uint64_t result;
    static_assert(sizeof(result) == sizeof(x));
    std::memcpy(&result, &x, sizeof(x));
    return result;
}

void accuracy(double x, double actual) {
    const double expected = std::exp(x);
    const auto a = bits(actual), b = bits(expected);
    const auto distance = a < b ? b-a : a-b;
    if (actual > 0 && std::isfinite(actual) && distance <= 3) return;
    std::cerr << std::setprecision(17) << "exp(" << x << ") expected " << expected
              << ", got " << actual << ", ULP distance " << distance << '\n';
    throw std::runtime_error("Vector exponential accuracy");
}

void close(double actual, double expected, double tolerance = 2e-14) {
    // A fixed absolute tolerance would hide a lost representable derivative.
    if (expected == 0 ? actual == 0 : std::abs(actual/expected - 1.0) <= tolerance) return;
    std::cerr << std::setprecision(17) << "Expected " << expected << ", got " << actual << '\n';
    throw std::runtime_error("Exponential derivative mismatch");
}

Buffer samples() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    Buffer x{0.0, -0.0, tiny, -tiny, 1e-18, -1e-18, 1e-9, -1e-9,
             700, -700, std::nextafter(700.0, 0.0), std::nextafter(-700.0, 0.0),
             0.25, -0.25, 1.0, -1.0};
    const double ln2 = std::log(2.0);
    for (int k = -1010; k <= 1009; ++k) {
        const double boundary = (k + 0.5) * ln2;
        const double power = (k < 0 ? k+1 : k) * ln2;
        x.insert(x.end(), {power, std::nextafter(boundary, -701.0), boundary,
                           std::nextafter(boundary, 701.0)});
    }
    std::minstd_rand rng(43127);
    std::uniform_real_distribution<double> moderate(-8.0, 8.0), wide(-700.0, 700.0);
    for (unsigned i = 0; i < 2048; ++i) {
        x.push_back(moderate(rng));
        x.push_back(wide(rng));
    }
    // Leave a partial group at every vector width.
    x.insert(x.end(), {0.125, -0.75, 17.0});
    return x;
}

void isolated(const af::Function& f, af::Backend target, af::Compilation mode, const Buffer& x) {
    const af::Accelerator original(f, target, mode), baseline(f, target, mode, standard);
    const af::Accelerator scalar(f, af::Backend::scalar);
    const af::Accelerator a(f, target, mode, packed);
    const af::JvpAccelerator j(f, target, mode, packed);
    const af::HvpAccelerator h(f, target, mode, packed);
    check(original.mathMode() == standard && af::JvpAccelerator(f, target, mode).mathMode() == standard &&
          af::HvpAccelerator(f, target, mode).mathMode() == standard, "Unexpected math default");
    check(a.mathMode() == packed && j.mathMode() == packed && h.mathMode() == packed,
          "Math mode lost during dispatch");
    auto old = original.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto direct = scalar.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto lean = a.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto ref = baseline.createWorkspace();
    auto w = a.createWorkspace();
    auto jw = j.createWorkspace();
    auto hw = h.createWorkspace();
    if (a.width() > 1) {
        // At 1/16 the even/odd polynomial has a known rounding fingerprint.
        // Tolerance checks alone would also pass if dispatch skipped SIMD.
        const Buffer probe(a.width() + 1, 0.0625);
        Buffer result(probe.size());
        a.evaluate(lean, probe, probe.size(), result);
        for (Index i = 0; i < a.width(); ++i)
            check(result[i] == 0x1.1082b577d34eep+0, "Packed exponential was bypassed");
        const auto last = result.back();
        baseline.evaluate(ref, probe, probe.size(), result);
        check(last == result.back(), "Exponential tail skipped standard math");
    }
    const auto n = x.size();
    Buffer d(n), plain(n), reference(n), v(n), g(n), jv(n), t(n, missing), hv(n), hg(n), product(n, missing);
    for (Index i = 0; i < n; ++i) d[i] = (static_cast<double>(i%9)-4.0)/4.0;
    original.evaluate(old, x, n, plain);
    baseline.evaluate(ref, x, n, reference);
    check(plain == reference, "Default behavior differs from explicit standard math");
    scalar.evaluate(direct, x, n, reference);
    check(plain == reference, "Standard mode differs from scalar replay");
    a.evaluate(lean, x, n, reference);
    a.evaluate(w, x, n, v, &g);
    check(reference == v, "Value-only and reverse exponential values differ");
    j.evaluate(jw, x, d, n, jv, t);
    h.evaluate(hw, x, d, n, hv, hg, product);
    const auto tail = a.width() == 1 ? 0 : n - n%a.width();
    for (Index i = 0; i < n; ++i) {
        accuracy(x[i], v[i]);
        accuracy(x[i], jv[i]);
        accuracy(x[i], hv[i]);
        if (i >= tail)
            check(v[i] == plain[i] && jv[i] == plain[i] && hv[i] == plain[i], "JVP or HVP tail");
        const auto expected = std::exp(x[i]);
        close(g[i], expected);
        close(hg[i], expected);
        close(t[i], expected*d[i]);
        close(product[i], expected*d[i]);
    }

    // One outlier per full group. Every value must come from the standard
    // path, including the other lanes, and scaled derivatives must survive.
    const Buffer outliers{-800, 709, std::nextafter(-700.0, -701.0),
                          std::nextafter(700.0, 701.0), -745, -750, -710};
    const auto width = a.width(), rows = outliers.size()*width;
    Buffer points(rows), seeds(rows, 0.5), prices(rows), grad(rows);
    for (Index i = 0; i < rows; ++i) points[i] = -1.375 + static_cast<double>(i)*0.125;
    for (Index i = 0; i < outliers.size(); ++i) {
        const auto lane = i*width + i%width;
        points[lane] = outliers[i];
        if (points[lane] < -700) seeds[lane] = i%2 ? 1e300 : -1e300;
    }
    Buffer values(rows), gradient(rows), tangent(rows), action(rows), weighted(rows);
    baseline.evaluate(ref, points, rows, prices, &grad);
    a.evaluate(w, points, rows, values, &gradient);
    check(values == prices && gradient == grad, "First-order fallback");
    j.evaluate(jw, points, seeds, rows, values, tangent);
    check(values == prices, "JVP fallback");
    h.evaluate(hw, points, seeds, rows, values, gradient, action);
    check(values == prices && gradient == grad, "HVP fallback");
    a.evaluateVjp(w, points, rows, values, seeds, weighted);
    for (Index i = 0; i < rows; ++i) {
        const double expected = points[i] < -700
            ? std::copysign(std::exp(points[i] + std::log(std::abs(seeds[i]))), seeds[i])
            : std::exp(points[i])*seeds[i];
        close(tangent[i], expected, 5e-13);
        close(action[i], expected, 5e-13);
        close(weighted[i], expected, 5e-13);
    }
}

void mixed(af::Backend target, af::Compilation mode) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto e = af::exp(x);
    const auto f = r.finalize({y*e + x*x, e, x+y});
    const af::Accelerator a(f, target, mode, packed);
    const af::JvpAccelerator j(f, target, mode, packed);
    const af::HvpAccelerator h(f, target, mode, packed);
    auto w = a.createWorkspace();
    auto jw = j.createWorkspace();
    auto hw = h.createWorkspace();
    constexpr Index rows = 19;
    Buffer points(2*rows), d(2*rows), prices(3*rows), grad(2*rows), t(3*rows), hv(rows), p(2*rows);
    for (Index i = 0; i < rows; ++i) {
        points[2*i] = static_cast<double>(i)/16;
        points[2*i+1] = 2 + static_cast<double>(i)/32;
        d[2*i] = 0.5;
        d[2*i+1] = 0.25;
    }
    const auto forward = [&] { a.evaluate(w, points, rows, prices, &grad); };
    const auto directional = [&] { j.evaluate(jw, points, d, rows, prices, t); };
    const auto second = [&] { h.evaluate(hw, points, d, rows, hv, grad, p); };
    forward();
    for (Index i = 0; i < rows; ++i) {
        const double u = points[2*i], v = points[2*i+1], z = std::exp(u);
        close(prices[3*i], v*z + u*u);
        accuracy(u, prices[3*i+1]);
        close(grad[2*i], v*z + 2*u);
        close(grad[2*i+1], z);
    }
    directional();
    second();
    for (Index i = 0; i < rows; ++i) {
        const double u = points[2*i], v = points[2*i+1], z = std::exp(u);
        close(hv[i], v*z + u*u);
        close(t[3*i], 0.5*(v*z+2*u) + 0.25*z);
        close(t[3*i+1], 0.5*z);
        close(t[3*i+2], 0.75);
        close(p[2*i], 0.5*(v*z+2) + 0.25*z);
        close(p[2*i+1], 0.5*z);
    }
    Buffer matrix(4);
    h.hessian(hw, {0.375, 2.0}, matrix);
    const double z = std::exp(0.375);
    close(matrix[0], 2*z+2);
    close(matrix[1], z);
    close(matrix[2], z);
    close(matrix[3], 0);

    // A failed vector group can replay earlier lanes with scalar exp.
    // Allow normal roundoff differences when checking the valid prefix.
    const auto fail = [&](auto run, std::initializer_list<Buffer*> outputs) {
        run();
        std::vector<Buffer> reference;
        for (auto dest : outputs) {
            reference.push_back(*dest);
            std::fill(dest->begin(), dest->end(), -999.0);
        }
        constexpr Index row = 9;
        const double saved = points[2*row];
        points[2*row] = 710;
        bool caught = false;
        try { run(); }
        catch (const std::overflow_error&) { caught = true; }
        check(caught, "Missing exponential overflow");
        Index k = 0;
        for (auto dest : outputs) {
            const auto prefix = row*(dest->size()/rows);
            for (Index i = 0; i < prefix; ++i) close((*dest)[i], reference[k][i]);
            for (Index i = prefix; i < dest->size(); ++i)
                check(std::isnan((*dest)[i]), "Stale exponential suffix");
            ++k;
        }
        points[2*row] = saved;
        run();
        k = 0;
        for (auto dest : outputs) check(*dest == reference[k++], "Recovery after overflow");
    };
    fail(forward, {&prices, &grad});
    fail(directional, {&prices, &t});
    fail(second, {&hv, &grad, &p});
}
} // namespace

int main() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize(af::exp(x));
    const auto data = samples();
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                        af::Backend::avx512, af::Backend::automatic}) {
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            isolated(f, target, mode, data);
            mixed(target, mode);
        }
    }
}
