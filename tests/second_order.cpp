#include <adjointforge/second_order.hpp>
#include <adjointforge/serialization.hpp>
#include <cmath>
#include <future>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Vector = std::vector<double>;

void check(bool ok) {
    if (!ok) throw std::runtime_error("Second-order contract");
}

template<class Error, class Call>
void throws(Call call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a second-order exception");
}

void buffers() {
    af::Recorder r;
    auto x = r.input();
    const auto f = r.finalize(x*x*x);
    const af::SecondOrder model(f);
    check(model.workspaceBytes() == 4 * sizeof(double) * f.nodeCount());
    auto old = model.createWorkspace();
    auto w = std::move(old);
    auto foreign = af::SecondOrder(af::deserialize(af::serialize(f))).createWorkspace();
    Vector input{3}, direction{4}, g{7}, hv{9}, wrong(2);
    using Invalid = std::invalid_argument;
    throws<Invalid>([&] { model.evaluate(old, input, direction, g, hv); });
    throws<Invalid>([&] { model.evaluate(foreign, input, direction, g, hv); });
    throws<Invalid>([&] { model.evaluate(w, wrong, direction, g, hv); });
    throws<Invalid>([&] { model.evaluate(w, input, wrong, g, hv); });
    throws<Invalid>([&] { model.evaluate(w, input, direction, wrong, hv); });
    throws<Invalid>([&] { model.evaluate(w, input, direction, g, wrong); });
    throws<Invalid>([&] { model.evaluate(w, input, direction, g, g); });
    throws<Invalid>([&] { model.evaluate(w, input, direction, input, hv); });
    throws<Invalid>([&] { model.evaluate(w, input, direction, g, direction); });
    throws<Invalid>([&] { model.hessian(w, input, input); });
    throws<Invalid>([&] { model.hessian(w, input, wrong); });
    throws<std::out_of_range>([&] { model.evaluate(w, input, direction, g, hv, 1); });
    throws<std::out_of_range>([&] { model.hessian(w, input, g, 1); });
    const auto inf = std::numeric_limits<double>::infinity();
    throws<std::domain_error>([&] { model.evaluate(w, input, {inf}, g, hv); });
    throws<std::domain_error>([&] { model.hessian(w, {inf}, hv); });
    check(input[0] == 3 && direction[0] == 4 && g[0] == 7 && hv[0] == 9);
    check(model.evaluate(w, input, input, g, hv) == 27 && g[0] == 27 && hv[0] == 54);
    old = w;
    model.hessian(old, input, hv);
    check(hv[0] == 18);

    af::Recorder constant;
    const af::SecondOrder fixed(constant.finalize(3.0));
    auto scratch = fixed.createWorkspace();
    Vector a, b;
    check(fixed.evaluate(scratch, {}, {}, a, b) == 3.0);
    fixed.hessian(scratch, {}, a);
}

void outputOrder() {
    // Reuse scratch across a later root, an input, a passive output, a
    // repeated intermediate and the full graph again. The shortened
    // sweeps must still overwrite every input derivative.
    af::Recorder r;
    const auto x = r.input(), y = r.input(), z = r.input();
    const auto early = x*x + 3*y;
    const auto late = early*z + y*y;
    const auto f = r.finalize({late, x, -0.0, early, y, early, af::sqrt(z)});
    const Vector point{2,-3,4}, direction{1,2,-1};
    const Vector full{16,6,-5}, unit{1,0,0}, head{4,3,0}, zero(3);
    const af::SecondOrder model(f);
    auto h = model.createWorkspace();
    auto w = f.createWorkspace();
    Vector g(3), hv(3), matrix(9), tangent(f.outputCount());
    w.setInputs(point);
    f.forward(w);
    for (unsigned repeat = 0; repeat < 3; ++repeat) {
        f.reverse(w, 0);
        check(w.gradient(2) == -5);
        f.reverse(w, 1);
        check(w.gradient(0) == 1 && w.gradient(1) == 0 && w.gradient(2) == 0);
        f.reverse(w, {0,0,0,2,0,-1,-0.0});
        check(w.gradient(0) == 4 && w.gradient(1) == 3 && w.gradient(2) == 0);
        f.reverse(w, {0,0,0,0,0,0,0});
        for (unsigned i = 0; i < 3; ++i) check(w.gradient(i) == 0);
        f.jvp(w, direction, tangent);
        check(tangent == Vector{33,1,0,10,2,10,-0.25});
        check(model.evaluate(h, point, direction, g, hv, 0) == -11 &&
              g == full && hv == Vector{4,1,10});
        model.hessian(h, point, matrix, 0);
        check(matrix == Vector{8,0,4,0,2,3,4,3,0});
        check(model.evaluate(h, point, direction, g, hv, 1) == 2 && g == unit && hv == zero);
        model.hessian(h, point, matrix, 1);
        check(matrix == Vector(9));
        check(std::signbit(model.evaluate(h, point, direction, g, hv, 2)) && g == zero && hv == zero);
        check(model.evaluate(h, point, direction, g, hv, 5) == -5 &&
              g == head && hv == Vector{2,0,0});
    }
    const Vector boundary{2,-3,0};
    throws<std::domain_error>([&] { model.evaluate(h, boundary, direction, g, hv, 6); });
    check(model.evaluate(h, boundary, direction, g, hv, 3) == -5 && g == head);
    // An invalid forward value is an error even after the selected root.
    throws<std::domain_error>([&] { model.evaluate(h, {2,-3,-1}, direction, g, hv, 1); });
    check(model.evaluate(h, point, direction, g, hv, 0) == -11 && g == full);
}

void singularities() {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    const auto root = af::sqrt(x);
    Vector g(2), hv(2), h(4);
    const af::SecondOrder branches(r.finalize({af::select(x > 0.0, root, y*y), root,
                                                af::pow(x, 1.5), af::pow(x, 2.0), af::hypot(x,y)}));
    auto scratch = branches.createWorkspace();
    const Vector point{0,2}, direction{-3,4};
    check(branches.evaluate(scratch, point, direction, g, hv) == 4.0);
    check(hv[0] == 0.0 && hv[1] == 8.0);
    for (auto k : {1u, 2u}) {
        throws<std::domain_error>([&] { branches.evaluate(scratch, point, direction, g, hv, k); });
        for (auto v : g) check(std::isnan(v));
        for (auto v : hv) check(std::isnan(v));
        throws<std::domain_error>([&] { branches.hessian(scratch, point, h, k); });
        for (auto v : h) check(std::isnan(v));
    }
    branches.evaluate(scratch, point, direction, g, hv, 3);
    check(hv[0] == -6.0 && hv[1] == 0.0);
    branches.hessian(scratch, {0,0}, h, 4);
    check(h == Vector(4));
    af::Recorder eager;
    auto a = eager.input(), b = eager.input();
    const af::SecondOrder model(eager.finalize({b*b, a/a}));
    auto w = model.createWorkspace();
    throws<std::domain_error>([&] { model.hessian(w, point, h); });
    model.hessian(w, {1,2}, h, 1);
    check(h == Vector(4));
}

void extremes() {
    af::Recorder r;
    auto x = r.input(), y = r.input();
    const af::SecondOrder model(r.finalize({af::hypot(x,y), x/y, x*x}));
    auto w = model.createWorkspace();
    Vector g(2), hv(2);
    model.evaluate(w, {1e-160,1e-160}, {1e155,1e155}, g, hv);
    check(hv == Vector(2)); // radial motion, terms would overflow before cancellation
    for (double t : {1e-150, 1e150}) {
        model.evaluate(w, {t,t}, {t,2*t}, g, hv, 1);
        check(std::abs(hv[0]*t+2) < 1e-13 && std::abs(hv[1]*t-3) < 1e-13);
    }
    model.evaluate(w, {0x1p300,0x1p-300}, {0x1p501,0x1p-100}, g, hv, 1);
    check(hv[0] == -0x1p500 && hv[1] == 0.0);
    af::Recorder tail;
    auto t = tail.input();
    const af::SecondOrder tiny(tail.finalize(1e300 * af::exp(t)));
    auto scratch = tiny.createWorkspace();
    Vector gradient(1), product(1);
    tiny.evaluate(scratch, {-800}, {1e300}, gradient, product);
    const double scaled = 1e300 * std::exp(-400);
    check(std::abs(product[0] / (scaled * scaled) - 1) < 1e-13);
    throws<std::overflow_error>([&] { model.evaluate(w, {0,1}, {1e308,0}, g, hv, 2); });
    check(std::isnan(g[0]) && std::isnan(hv[0]));
    model.evaluate(w, {1,1}, {1,0}, g, hv, 2);
    check(hv[0] == 2);
}

void matrixCapacity() {
    // At 65536 inputs a naive 32-bit square would wrap to zero and
    // accidentally accept the empty matrix below.
    if (sizeof(std::size_t) != 4) return;
    af::Recorder r;
    constexpr std::size_t count = 65536;
    for (std::size_t i = 0; i < count; ++i) (void)r.input();
    const af::SecondOrder model(r.finalize(3.0));
    auto scratch = model.createWorkspace();
    Vector x(count), matrix;
    throws<std::length_error>([&] { model.hessian(scratch, x, matrix); });
}

void threads() {
    af::Recorder r;
    auto x = r.input();
    const af::SecondOrder model(r.finalize(x*x*x));
    auto run = [&](int offset) {
        auto w = model.createWorkspace();
        Vector g(1), hv(1);
        for (int i = 1; i < 200; ++i) {
            const double n = i + offset;
            model.evaluate(w, {n}, {2}, g, hv);
            check(g[0] == 3*n*n && hv[0] == 12*n);
        }
    };
    auto task = std::async(std::launch::async, run, 1);
    run(-75);
    task.get();
}
} // namespace

int main() {
    buffers();
    outputOrder();
    singularities();
    extremes();
    matrixCapacity();
    threads();
}
