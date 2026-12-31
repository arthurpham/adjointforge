#include <adjointforge/hvp.hpp>
#include <adjointforge/jvp.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
constexpr std::size_t rows = 19;
constexpr double largest = (std::numeric_limits<double>::max)();
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

struct Batch {
    Buffer x, d, values, gradients, tangents, products;
    explicit Batch(std::size_t n) : x(rows*n), d(rows*n), values(rows), gradients(rows*n),
                                     tangents(rows), products(rows*n) {}
};

void exact(const Buffer& got, const Buffer& expected, const char* field, bool signs = false) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (got.at(i) != expected[i] || (signs && std::signbit(got[i]) != std::signbit(expected[i])))
            throw std::runtime_error(field);
}

// Every expected result below is exactly representable. Start each path
// with NaNs so no previous pass can hide a missing store.
void verify(const af::Function& f, af::Backend target, af::Compilation mode,
            const Batch& s, bool signs = false) {
    const af::Accelerator first(f, target, mode);
    const af::JvpAccelerator forward(f, target, mode);
    const af::HvpAccelerator second(f, target, mode);
    auto prices = first.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto reverse = first.createWorkspace();
    auto jvp = forward.createWorkspace();
    auto hvp = second.createWorkspace();
    Buffer y(rows, missing), g(s.x.size(), missing), t(rows, missing), h(s.x.size(), missing);
    first.evaluate(prices, s.x, rows, y);
    exact(y, s.values, "Fused value", signs);
    std::fill(y.begin(), y.end(), missing);
    first.evaluate(reverse, s.x, rows, y, &g);
    exact(y, s.values, "Fused reverse value", signs);
    exact(g, s.gradients, "Fused gradient");
    std::fill(y.begin(), y.end(), missing);
    forward.evaluate(jvp, s.x, s.d, rows, y, t);
    exact(y, s.values, "Fused JVP value", signs);
    exact(t, s.tangents, "Fused directional derivative");
    std::fill(y.begin(), y.end(), missing);
    std::fill(g.begin(), g.end(), missing);
    second.evaluate(hvp, s.x, s.d, rows, y, g, h);
    exact(y, s.values, "Fused HVP value", signs);
    exact(g, s.gradients, "Fused HVP gradient");
    exact(h, s.products, "Fused Hessian-vector product");
}

void singleRounding(af::Backend target, af::Compilation mode) {
    af::Recorder r;
    const auto a = r.input(), b = r.input(), c = r.input();
    Batch s(3);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto j = 3*i;
        // (1 + 2^-27)(1 - 2^-27) rounds to 1 without fusion.
        // Alternate which of the two tangent products must retain the residual.
        s.x[j] = 1.0 + 0x1p-27;
        s.x[j+1] = 1.0 - 0x1p-27;
        s.x[j+2] = s.d[j+2] = -1.0;
        s.d[j + i%2] = s.x[j + i%2];
        s.values[i] = s.tangents[i] = -0x1p-54;
        if (i%6 == 2) {
            // The product alone overflows. The exact sum is finite.
            s.x[j] = s.d[j] = largest;
            s.x[j+1] = 2.0;
            s.x[j+2] = s.d[j+2] = -largest;
            s.values[i] = s.tangents[i] = largest;
        } else if (i%6 == 3) {
            s.x[j] = s.x[j+2] = -0.0;
            s.x[j+1] = 1.0;
            s.d[j+1] = s.d[j+2] = 0.0;
            s.values[i] = -0.0;
            s.tangents[i] = 0.0;
        }
        s.gradients[j] = s.x[j+1];
        s.gradients[j+1] = s.x[j];
        s.gradients[j+2] = 1.0;
        s.products[j] = s.d[j+1];
        s.products[j+1] = s.d[j];
    }
    verify(r.finalize(af::fma(a, b, c)), target, mode, s, true);
}

void repeated(af::Backend target, af::Compilation mode) {
    af::Recorder r;
    const auto a = r.input(), b = r.input();
    Batch square(2), all(2), cancel(2);
    constexpr double scale = 0x1p60;
    for (std::size_t i = 0; i < rows; ++i) {
        const auto j = 2*i;
        const double x = (static_cast<double>(i) - 8.0) / 4.0;
        const double dx = (static_cast<double>(i%7) - 3.0) / 2.0;
        for (auto* s : {&square, &all, &cancel}) {
            s->x[j] = x;
            s->x[j+1] = -1.0;
            s->d[j] = dx;
        }
        square.values[i] = x*x - 1.0;
        square.gradients[j] = 2*x;
        square.gradients[j+1] = 1.0;
        square.tangents[i] = 2*x*dx;
        square.products[j] = 2*dx;
        all.values[i] = x*x + x;
        all.gradients[j] = 2*x + 1.0;
        all.tangents[i] = (2*x + 1.0)*dx;
        all.products[j] = 2*dx;

        // Adding +scale and -scale separately would erase the unit
        // adjoint from the outer addition.
        cancel.values[i] = x;
        cancel.gradients[j] = 1.0;
        cancel.gradients[j+1] = scale*x;
        cancel.tangents[i] = dx;
        cancel.products[j+1] = scale*dx;
    }
    verify(r.finalize(af::fma(a, a, b)), target, mode, square);
    verify(r.finalize(af::fma(a, a, a)), target, mode, all);
    verify(r.finalize(scale*af::fma(a, b, a) + a), target, mode, cancel);
    verify(r.finalize(scale*af::fma(b, a, a) + a), target, mode, cancel);
}

// The repeated factor is also the seed. The legacy MinGW runtime loses
// a bit here. Check both operand orders in full blocks and tails.
void seeded(af::Backend target, af::Compilation mode) {
    af::Recorder r;
    const auto a = r.input(), b = r.input();
    Batch s(2);
    Buffer seeds(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto sign = i%2 ? -1.0 : 1.0;
        const auto j = 2*i;
        seeds[i] = s.d[j] = s.x[j] = sign*0x1.9c8c7469056ebp0;
        s.x[j+1] = 0.3125;
        s.values[i] = s.tangents[i] = sign*0x1.0ebc2c64eb90ap1;
        s.gradients[j] = 1.3125;
        s.gradients[j+1] = s.products[j+1] = s.x[j];
    }
    for (auto expr : {af::fma(a, b, a), af::fma(b, a, a)}) {
        const auto f = r.finalize(expr);
        verify(f, target, mode, s);
        const af::Accelerator plan(f, target, mode);
        auto work = plan.createWorkspace();
        Buffer prices(rows, missing), g(s.x.size(), missing);
        plan.evaluateVjp(work, s.x, rows, prices, seeds, g);
        exact(prices, s.values, "Seeded fused value");
        for (std::size_t i = 0; i < rows; ++i)
            if (g[2*i] != s.values[i] || g[2*i+1] != 0x1.4c6a31e0c8a4cp1)
                throw std::runtime_error("Seeded fused gradient");
    }
}

template<class Call>
void fails(Call call, Buffer& y, Buffer* g = nullptr, Buffer* t = nullptr, Buffer* h = nullptr) {
    for (auto* buf : {&y, g, t, h})
        if (buf) std::fill(buf->begin(), buf->end(), -99.0);
    try {
        call();
        throw std::runtime_error("Missing fused overflow");
    } catch (const std::overflow_error&) {}
    auto check = [](const Buffer& buffer, std::size_t columns, double expected) {
        for (std::size_t i = 0; i < buffer.size(); ++i)
            if (i/columns < 9 ? buffer[i] != expected : !std::isnan(buffer[i]))
                throw std::runtime_error("Wrong prefix or missing NaN suffix");
    };
    check(y, 1, 2.0);
    if (g) check(*g, 3, 2.0);
    if (t) check(*t, 1, 6.0);
    if (h) {
        for (std::size_t i = 0; i < h->size(); ++i)
            if (i/3 < 9 ? (*h)[i] != (i%3 == 2 ? 0.0 : 2.0) : !std::isnan((*h)[i]))
                throw std::runtime_error("Wrong HVP failure boundary");
    }
}

void overflow(af::Backend target, af::Compilation mode) {
    af::Recorder r;
    const auto a = r.input(), b = r.input(), c = r.input();
    const auto f = r.finalize(2.0 * af::fma(a, b, c));
    const af::Accelerator first(f, target, mode);
    const af::JvpAccelerator forward(f, target, mode);
    const af::HvpAccelerator second(f, target, mode);
    auto prices = first.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto reverse = first.createWorkspace();
    auto jvp = forward.createWorkspace();
    auto hvp = second.createWorkspace();
    Buffer x(3*rows, 1.0), d(3*rows, 1.0), y(rows), g(x.size()), t(rows), h(x.size());
    for (std::size_t i = 0; i < rows; ++i) x[3*i+2] = 0.0;
    auto value = [&] { first.evaluate(prices, x, rows, y); };
    auto gradient = [&] { first.evaluate(reverse, x, rows, y, &g); };
    auto tangent = [&] { forward.evaluate(jvp, x, d, rows, y, t); };
    auto product = [&] { second.evaluate(hvp, x, d, rows, y, g, h); };

    constexpr std::size_t j = 3*9;
    x[j] = largest;
    x[j+1] = 2.0;
    fails(value, y);
    fails(gradient, y, &g);
    fails(tangent, y, nullptr, &t);
    fails(product, y, &g, nullptr, &h);

    x[j] = 0.0;
    x[j+1] = largest;
    d[j] = 0.0;
    fails(gradient, y, &g); // Only the reverse contribution overflows.
    fails(product, y, &g, nullptr, &h);
    x[j+1] = 2.0;
    d[j] = largest;
    fails(tangent, y, nullptr, &t);
    x[j+1] = 0.0;
    fails(product, y, &g, nullptr, &h); // Only the product overflows.

    x[j] = x[j+1] = d[j] = 1.0;
    value();
    if (y[j/3] != 2.0) throw std::runtime_error("Value workspace did not recover");
    gradient();
    if (g[j] != 2.0) throw std::runtime_error("Gradient workspace did not recover");
    tangent();
    if (t[j/3] != 6.0) throw std::runtime_error("JVP workspace did not recover");
    product();
    if (y.back() != 2.0 || h[j+1] != 2.0)
        throw std::runtime_error("HVP workspace did not recover");
}
} // namespace

int main() {
    // A request for an unavailable width also exercises scalar fallback.
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                        af::Backend::avx512, af::Backend::automatic}) {
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            singleRounding(target, mode);
            repeated(target, mode);
            seeded(target, mode);
            overflow(target, mode);
        }
    }
}
