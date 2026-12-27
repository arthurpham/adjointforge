#include <adjointforge/cache.hpp>
#include <adjointforge/tuning.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Index = std::size_t;
constexpr auto math = af::MathMode::vectorMath;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

std::uint64_t bits(double x) {
    std::uint64_t result;
    std::memcpy(&result, &x, sizeof(x));
    return result;
}

void logarithm(double actual, double expected) {
    const auto a = bits(actual), b = bits(expected);
    const auto distance = a < b ? b-a : a-b;
    if (std::isfinite(actual) && distance <= 3 && (expected != 0 || a == b)) return;
    std::cerr << "log result " << actual << ", expected " << expected
              << ", ULP distance " << distance << '\n';
    throw std::runtime_error("Logarithm accuracy or sign");
}

void close(double actual, double expected) {
    if (expected == 0 ? actual == 0 : std::abs(actual/expected - 1.0) <= 4e-14) return;
    std::cerr << "got " << actual << ", expected " << expected << '\n';
    throw std::runtime_error("Normal probability or derivative mismatch");
}

Buffer logarithmInputs(bool plusOne) {
    Buffer x;
    const auto around = [&](double t) {
        for (auto v : {std::nextafter(t, -1.0), t, std::nextafter(t, 1e308)})
            if (v > (plusOne ? -1.0 : 0.0)) x.push_back(v);
    };
    for (int k = -1022; k <= 1023; ++k) {
        const double v = std::ldexp(1.0, k);
        around(v - (plusOne ? 1.0 : 0.0));
        around(v * std::sqrt(0.5) - (plusOne ? 1.0 : 0.0));
    }
    const double least = std::numeric_limits<double>::denorm_min();
    x.insert(x.end(), {least, (std::numeric_limits<double>::min)(),
                       (std::numeric_limits<double>::max)()});
    if (plusOne) x.insert(x.end(), {-0.0, 0.0, -least, least, -0x1p-55, 0x1p-55,
                                    -0x1p-30, 0x1p-30, std::nextafter(-1.0, 0.0)});
    std::minstd_rand rng(281);
    std::uniform_real_distribution<double> sample(0.001, 2.0);
    for (Index i = 0; i < 2048; ++i) x.push_back(sample(rng) - (plusOne ? 1.0 : 0.0));
    return x;
}

void logs(af::Backend backend, af::Compilation mode, bool plusOne, const Buffer& x) {
    af::Recorder r;
    const auto a = r.input();
    const auto f = r.finalize(plusOne ? af::log1p(a) : af::log(a));
    const af::Accelerator plan(f, backend, mode, math);
    auto w = plan.createWorkspace(af::WorkspaceMode::valuesOnly);
    Buffer y(x.size(), missing);
    plan.evaluate(w, x, x.size(), y);
    for (Index i = 0; i < x.size(); ++i)
        logarithm(y[i], plusOne ? std::log1p(x[i]) : std::log(x[i]));

    Buffer points(19, 1.0), directions(19, 0.5), values(19), g(19), h(19), t(19);
    const af::JvpAccelerator forward(f, backend, mode, math);
    const af::HvpAccelerator second(f, backend, mode, math);
    auto jw = forward.createWorkspace();
    auto hw = second.createWorkspace();
    for (Index row : {0u, 9u, 18u}) {
        points[row] = plusOne ? -1.0 : 0.0;
        bool caught = false;
        try { second.evaluate(hw, points, directions, points.size(), values, g, h); }
        catch (const std::domain_error&) { caught = true; }
        check(caught, "Missing logarithm domain error");
        for (Index i = 0; i < points.size(); ++i) {
            if (i < row) {
                logarithm(values[i], plusOne ? std::log(2.0) : 0.0);
                close(g[i], plusOne ? 0.5 : 1.0);
                close(h[i], plusOne ? -0.125 : -0.5);
            } else check(std::isnan(values[i]) && std::isnan(g[i]) && std::isnan(h[i]),
                         "Incorrect logarithm failure suffix");
        }
        points[row] = 1.0;
        second.evaluate(hw, points, directions, points.size(), values, g, h);
        forward.evaluate(jw, points, directions, points.size(), values, t);
        for (Index i = 0; i < points.size(); ++i) {
            close(t[i], plusOne ? 0.25 : 0.5);
            close(h[i], plusOne ? -0.125 : -0.5);
        }
    }
}

void probabilities(af::Backend backend, af::Compilation mode, bool cdf, const Buffer& x) {
    af::Recorder r;
    const auto z = r.input();
    const auto f = r.finalize(cdf ? af::normal_cdf(z) : af::normal_pdf(z));
    const af::Accelerator plan(f, backend, mode, math);
    const af::Accelerator standard(f, backend, mode);
    const af::Accelerator old(f, backend, mode, af::MathMode::vectorExp);
    const af::JvpAccelerator j(f, backend, mode, math);
    const af::HvpAccelerator h(f, backend, mode, math);
    auto w = plan.createWorkspace();
    auto sw = standard.createWorkspace();
    auto ow = old.createWorkspace();
    auto jw = j.createWorkspace();
    auto hw = h.createWorkspace();
    const auto n = x.size();
    Buffer d(n), y(n, missing), v(n), t(n, missing), g(n, missing), hg(n, missing),
           p(n, missing), ref(n);
    for (Index i = 0; i < n; ++i) d[i] = i%2 ? -0.75 : 0.5;
    standard.evaluate(sw, x, n, ref);
    old.evaluate(ow, x, n, v);
    check(v == ref, "Exponential-only mode changed");
    plan.evaluate(w, x, n, y, &g);
    j.evaluate(jw, x, d, n, v, t);
    check(v == y, "Normal JVP values");
    h.evaluate(hw, x, d, n, v, hg, p);
    check(v == y, "Normal HVP values");
    for (Index i = 0; i < n; ++i) {
        const double a = x[i], pdf = 0.39894228040143267794 * std::exp(-0.5*a*a);
        const double gradient = cdf ? pdf : -a*pdf;
        const double second = cdf ? -a*pdf : (a-1)*(a+1)*pdf;
        check(y[i] >= 0 && y[i] <= 1, "Invalid distribution range");
        close(y[i], ref[i]);
        close(g[i], gradient);
        close(hg[i], gradient);
        close(t[i], gradient*d[i]);
        close(p[i], second*d[i]);
    }

    // One outlier relegates its whole group to checked lane math.
    const double limit = cdf ? 8.0 : 36.0;
    const auto width = plan.width();
    Buffer mixed(7*width, 0.375), seeds(mixed.size(), 0.5);
    Index k = 0;
    for (double outlier : {std::nextafter(limit, 40.0), -37.5, 39.0, -40.0, 50.0, -60.0, 1e300}) {
        const auto lane = k*width + k%width;
        mixed[lane] = outlier;
        seeds[lane] = 1e300;
        ++k;
    }
    const auto count = mixed.size();
    Buffer normal(count), expected(count), got(count), actual(count);
    standard.evaluateVjp(sw, mixed, count, normal, seeds, expected);
    plan.evaluateVjp(w, mixed, count, got, seeds, actual);
    check(got == normal && actual == expected, "Tail values or scaled adjoints");
    j.evaluate(jw, mixed, seeds, count, got, actual);
    check(got == normal && actual == expected, "Tail tangent");
    check(expected[2*width + 2%width] != 0.0, "Lost scaled tail derivative");
}

// A tiny output weight can erase the local curvature before the large
// direction rescales it. Check full SIMD groups and the final partial group.
void scaledCurvature(af::Backend backend, af::Compilation mode, bool cdf) {
    af::Recorder r;
    const auto x = r.input();
    const double scale = cdf ? (std::numeric_limits<double>::min)() : 1e-300;
    const auto f = r.finalize(scale * (cdf ? af::normal_cdf(x) : af::normal_pdf(x)));
    const af::HvpAccelerator plan(f, backend, mode, math);
    auto w = plan.createWorkspace();
    constexpr Index n = 19;
    Buffer points(n), directions(n), values(n), gradient(n), result(n, missing);
    for (Index i = 0; i < n; ++i) {
        points[i] = (i%2 ? -1 : 1) * (cdf ? 8.0 : 20.0);
        directions[i] = i%3 ? 1e300 : -1e300;
    }
    plan.evaluate(w, points, directions, n, values, gradient, result);
    for (Index i = 0; i < n; ++i) {
        const double a = points[i];
        const double pdf = 0.39894228040143267794 * std::exp(-0.5*a*a);
        const double expected = (scale*directions[i]) * (cdf ? -a : a*a - 1.0) * pdf;
        check(std::isnormal(expected), "Scaled curvature fixture lost range");
        close(result[i], expected);
        if (!cdf) check(gradient[i] == 0.0, "Density gradient should round to zero");
    }
}

void integration() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto f = r.finalize(af::log(x) + af::log1p(y) + af::normal_cdf(x*y) + af::normal_pdf(y));
    const auto backend = af::Backend::automatic;
    const auto mode = af::Compilation::jit;
    af::AcceleratorCache cache(3);
    const auto a = cache.getHvp(f, backend, mode, math);
    auto w = a.createWorkspace();
    auto other = cache.getHvp(f, backend, mode, af::MathMode::vectorExp);
    check(other.mathMode() != a.mathMode() && cache.stats().hits == 0, "Math cache collision");
    const af::HvpAccelerator scalar(f, af::Backend::scalar);
    auto sw = scalar.createWorkspace();
    Buffer expected(4), actual(4);
    for (const Buffer point : {Buffer{1.5, 0.625}, Buffer{2.25, -0.5}}) {
        scalar.hessian(sw, point, expected);
        a.hessian(w, point, actual);
        for (Index i = 0; i < actual.size(); ++i) close(actual[i], expected[i]);
    }
    const auto tuned = af::tuneGradient(f, Buffer(66, 0.5), 33, 0, {mode}, math);
    check(tuned.plan.mathMode() == math, "Tuner lost vector math");
}
} // namespace

int main() {
    const auto plain = logarithmInputs(false), shifted = logarithmInputs(true);
    Buffer normal;
    for (int k = -4096; k <= 4096; ++k) normal.push_back(k / 512.0);
    for (double z : {-36.0, -8.0, -1.0, -0.0, 0.0, 1.0, 8.0, 36.0}) {
        normal.push_back(std::nextafter(z, 0.0));
        normal.push_back(z);
        normal.push_back(std::nextafter(z, 40.0));
    }
    for (auto backend : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                         af::Backend::avx512, af::Backend::automatic}) {
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            logs(backend, mode, false, plain);
            logs(backend, mode, true, shifted);
            probabilities(backend, mode, true, normal);
            probabilities(backend, mode, false, normal);
            scaledCurvature(backend, mode, true);
            scaledCurvature(backend, mode, false);
        }
    }
    integration();
}
