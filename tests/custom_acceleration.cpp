#include "custom_model.hpp"
#include <adjointforge/cache.hpp>
#include <adjointforge/parallel.hpp>
#include <cmath>

namespace {
using namespace custom_test;
constexpr Index rows = 49;
constexpr auto jit = af::Compilation::jit;

void checkRows(const af::Function& f, af::Backend target, af::Compilation mode) {
    af::AcceleratorCache cache(3);
    const auto price = cache.get(f, target, mode);
    const auto jvp = cache.getJvp(f, target, mode);
    const auto hvp = cache.getHvp(f, target, mode);
    auto w = price.createWorkspace();
    auto j = jvp.createWorkspace();
    auto h = hvp.createWorkspace();
    Data x(2*rows), d(2*rows), y(5*rows), t(5*rows), g(2*rows), p(2*rows), v(rows);
    Data ey, et, eg, ep, ev;
    for (Index i = 0; i < rows; ++i) {
        x[2*i] = static_cast<double>(i%11)-5;
        x[2*i+1] = static_cast<double>(i%5)-2;
        d[2*i] = i%2 ? 2 : 0;
        d[2*i+1] = static_cast<double>(i%3)-1;
        const Reference ref(x[2*i],x[2*i+1],d[2*i],d[2*i+1]);
        ey.insert(ey.end(), ref.values.begin(), ref.values.end());
        et.insert(et.end(), ref.tangents.begin(), ref.tangents.end());
        eg.insert(eg.end(), ref.gradient.begin(), ref.gradient.end());
        ep.insert(ep.end(), ref.product.begin(), ref.product.end());
        ev.push_back(ref.values.front());
    }
    cache.clear(); // Detached plans must still own all callback state.
    price.evaluate(w, x, rows, y, &g);
    check(y == ey && g == eg, "Packed custom gradient");
    jvp.evaluate(j, x, d, rows, y, t);
    check(y == ey && t == et, "Packed custom JVP");
    hvp.evaluate(h, x, d, rows, v, g, p);
    check(v == ev && g == eg && p == ep, "Packed custom HVP");
    Data matrix(4);
    hvp.hessian(h, {1,2}, matrix);
    check(matrix == Reference(1,2,2,-1).matrix, "Packed custom Hessian");
    if (mode != jit) return;
    if (price.compiled())
        check(jvp.compiledJvp() && hvp.compiledHvp(), "Arithmetic around custom calls lost JIT");

    af::ParallelEvaluator pool(price, 3, af::WorkspaceMode::valuesAndGradients, 1);
    af::ParallelJvpEvaluator dual(jvp, 3, 1);
    af::ParallelHvpEvaluator second(hvp, 3, 1);
    y.assign(y.size(), 0);
    t.assign(t.size(), 0);
    p.assign(p.size(), 0);
    pool.evaluate(x, rows, y, &g);
    check(y == ey && g == eg, "Parallel custom gradient");
    dual.evaluate(x, d, rows, y, t);
    check(y == ey && t == et, "Parallel custom JVP");
    second.evaluate(x, d, rows, v, g, p);
    check(v == ev && g == eg && p == ep, "Parallel custom HVP");
}

// Non-numerical callback exceptions must also return the exact failed prefix.
struct UserError {};
void errors(af::Backend target) {
    const af::CustomUnary f([](double x) {
        if (x == -1) throw UserError{};
        return x*x;
    }, [](double x) {
        if (x == -2) throw UserError{};
        return 2*x;
    }, [](double x) {
        if (x == -3) throw UserError{};
        return 2.0;
    });
    af::Recorder r;
    const auto a = r.input(), b = f(a);
    const auto model = r.finalize(b+1);
    const af::Accelerator price(model, target, jit);
    const af::JvpAccelerator jvp(model, target, jit);
    const af::HvpAccelerator hvp(model, target, jit);
    auto w = price.createWorkspace();
    auto j = jvp.createWorkspace();
    auto h = hvp.createWorkspace();
    af::ParallelHvpEvaluator pool(hvp, 3, 1);
    Data x(rows, 2), d(rows, 3), y(rows), g(rows), p(rows);
    auto run = [&](int failure, auto action, bool hasProduct, double first) {
        constexpr Index failed = 9;
        x[failed] = failure;
        rejects<UserError>(action);
        for (Index i = 0; i < rows; ++i) {
            if (i < failed) {
                check(y[i] == 5 && g[i] == first, "Lost prefix after user exception");
                if (hasProduct) check(p[i] == 6, "Lost HVP prefix");
            } else {
                check(std::isnan(y[i]) && std::isnan(g[i]), "Stale custom result");
                if (hasProduct) check(std::isnan(p[i]), "Stale custom HVP");
            }
        }
        x[failed] = 2;
        action();
        check(y.back() == 5 && g.back() == first && (!hasProduct || p.back() == 6), "Recovery");
    };
    for (int failure : {-1,-2}) {
        run(failure, [&] { price.evaluate(w,x,rows,y,&g); }, false, 4);
        run(failure, [&] { jvp.evaluate(j,x,d,rows,y,g); }, false, 12);
    }
    for (int failure : {-1,-2,-3}) {
        run(failure, [&] { hvp.evaluate(h,x,d,rows,y,g,p); }, true, 4);
        run(failure, [&] { pool.evaluate(x,d,rows,y,g,p); }, true, 4);
    }

    // Packed tangent evaluation is speculative. Scalar retry drops the
    // unselected derivative without hiding invalid primal values.
    const auto routed = r.finalize(af::select(a < 0, a*a, b));
    const af::JvpAccelerator choice(routed, target, jit);
    auto cw = choice.createWorkspace();
    x[1] = -2;
    choice.evaluate(cw,x,d,rows,y,g);
    check(g[1] == -12 && y[1] == 4, "Speculative custom JVP");
    const af::HvpAccelerator curved(routed, target, jit);
    auto hw = curved.createWorkspace();
    curved.evaluate(hw,x,d,rows,y,g,p);
    check(p[1] == 6 && y[1] == 4 && g[1] == -4, "Speculative custom HVP");
    Data matrix(1);
    curved.hessian(hw, {-2}, matrix);
    check(matrix[0] == 2, "Unselected Hessian");
}

void repeated(af::Backend target) {
    for (const auto& test : repeatedCases()) {
        const auto f = repeatedModel(test);
        const af::HvpAccelerator h(f, target, jit);
        auto w = h.createWorkspace();
        Data x(rows,0), d(rows,test.direction), v(rows), g(rows), p(rows);
        h.evaluate(w, x, d, rows, v, g, p);
        check(v == x && g == x && p == Data(rows,test.expected), "Repeated packed curvature");
        if (test.direction == 1) {
            Data matrix(1);
            h.hessian(w, {0}, matrix);
            check(matrix[0] == test.expected, "Repeated packed Hessian");
        }
    }
}

void weighted(af::Backend target) {
    for (const auto& test : weightedCases()) {
        const af::HvpAccelerator h(weightedModel(test), target, jit);
        auto w = h.createWorkspace();
        Data point(2*rows), d(2*rows), expected(2*rows), v(rows), g(2*rows), p(2*rows);
        for (Index i = 0; i < rows; ++i) {
            const double scale = i%3 == 0 ? 1 : (i%3 == 1 ? -1 : 0);
            for (Index j = 0; j < 2; ++j) {
                d[2*i+j] = scale*test.direction[j];
                expected[2*i+j] = scale*test.expected[j];
            }
        }
        h.evaluate(w, point, d, rows, v, g, p);
        check(g == point && p == expected, "Weighted packed curvature");
    }
}

void sparse() {
    const af::SparseJacobian plan(model());
    af::ParallelSparseJacobian pool(plan, 3);
    Data values(5), entries(plan.nonzeros());
    pool.evaluate({1,2}, values, entries);
    check(entries == Data{194,457,8,19,8,22,16}, "Parallel custom sparse Jacobian");
}
} // namespace

int main() {
    const auto f = model();
    for (auto target : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        checkRows(f, target, af::Compilation::interpret);
        checkRows(f, target, jit);
        repeated(target);
        weighted(target);
        errors(target);
    }
    sparse();
}
