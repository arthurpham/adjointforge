#include <adjointforge/tuning.hpp>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Vector = std::vector<double>;
using Index = std::size_t;
using Clock = std::chrono::steady_clock;
constexpr Index n = 17;
constexpr af::TuningOptions options{af::Compilation::jit};

double payment(Index i) { return i + 1 == n ? 103.0 : 3.0; }
double years(Index i) { return static_cast<double>(i + 1); }

af::Function model() {
    af::Recorder r;
    af::Scalar price = 0.0;
    for (Index i = 0; i < n; ++i)
        price += payment(i) * exp(-years(i) * r.input());
    return r.finalize(price);
}

template<class Tune>
auto report(const char* operation, Index rows, Tune tune) {
    const auto start = Clock::now();
    const auto result = tune();
    const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
    std::cout << operation << ", " << rows << " rows, tuning time " << std::fixed
              << std::setprecision(3) << elapsed.count() << " ms\n"
              << "Backend     Mode      Workspace bytes    Code bytes      ns/row\n";
    for (const auto& t : result.timings) {
        const bool compiled = t.compilation == af::Compilation::jit;
        std::cout << std::left << std::setw(12) << af::backendName(t.backend)
                  << std::setw(12) << (compiled ? "JIT" : "interpret") << std::right
                  << std::setw(13) << t.workspaceBytes << std::setw(14) << t.codeBytes
                  << std::setw(12) << std::setprecision(2)
                  << t.medianNanoseconds / static_cast<double>(rows)
                  << (result.plan.backend() == t.backend && result.plan.compiled() == compiled
                      ? "  selected" : "") << '\n';
    }
    return result.plan;
}

void check(double got, double expected) {
    if (!(std::abs(got - expected) <= 1e-12 * (1.0 + std::abs(expected))))
        throw std::runtime_error("Tuned plan failed independent curve check");
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) return 2;
    const Index rows = smoke ? 19 : 1027;
    const auto f = model();
    std::cout << "Annual coupon bond, " << n << " dates, " << f.nodeCount() << " nodes\n";
    Vector x(rows*n), shifts(rows*n), weights(rows);
    for (Index k = 0; k < x.size(); ++k) {
        x[k] = -0.02 + 0.001 * static_cast<double>((k * 19) % 97);
        shifts[k] = k % 2 ? 0.0001 : -0.0001;
    }
    for (Index i = 0; i < rows; ++i) weights[i] = i % 2 ? 0.5 : -1.0;

    const auto values = report("Price", rows, [&] { return af::tuneValues(f, x, rows, options); });
    const auto gradient = report("Gradient", rows, [&] {
        return af::tuneGradient(f, x, rows, 0, options);
    });
    const auto vjp = report("Weighted gradient", rows, [&] {
        return af::tuneVjp(f, x, rows, weights, options);
    });
    const auto jvp = report("Jacobian-vector product", rows, [&] {
        return af::tuneJvp(f, x, shifts, rows, options);
    });
    const auto hvp = report("Hessian-vector product", rows, [&] {
        return af::tuneHvp(f, x, shifts, rows, 0, options);
    });
    Vector point(x.begin(), x.begin() + n);
    const auto dense = report("Dense Hessian", 1, [&] {
        return af::tuneHessian(f, point, 0, options);
    });

    // Validate the retained plans on a separate curve set.
    for (auto& rate : x) rate += 0.001;
    auto w0 = values.createWorkspace(af::WorkspaceMode::valuesOnly);
    auto w1 = gradient.createWorkspace();
    auto w2 = vjp.createWorkspace();
    auto w3 = hvp.createWorkspace();
    auto w4 = dense.createWorkspace();
    auto directional = jvp.createWorkspace();
    Vector prices(rows), moves(rows);
    jvp.evaluate(directional, x, shifts, rows, prices, moves);
    Vector p0(rows), p1(rows), p2(rows), p3(rows), g1(n*rows), g2(n*rows),
           g3(n*rows), h(n*rows), matrix(n*n);
    values.evaluate(w0, x, rows, p0);
    gradient.evaluate(w1, x, rows, p1, &g1);
    vjp.evaluateVjp(w2, x, rows, p2, weights, g2);
    hvp.evaluate(w3, x, shifts, rows, p3, g3, h);
    for (Index i = 0; i < n; ++i) point[i] = x[i];
    dense.hessian(w4, point, matrix);
    for (Index row = 0; row < rows; ++row) {
        double price = 0, move = 0;
        for (Index i = 0; i < n; ++i) {
            const Index k = row*n + i;
            const double t = years(i), pv = payment(i) * std::exp(-t * x[k]);
            price += pv;
            move -= t * pv * shifts[k];
            check(g1[k], -t * pv);
            check(g2[k], -t * pv * weights[row]);
            check(g3[k], -t * pv);
            check(h[k], t*t * pv * shifts[k]);
            if (row == 0)
                for (Index j = 0; j < n; ++j) check(matrix[i*n+j], i == j ? t*t * pv : 0.0);
        }
        check(prices[row], price);
        check(moves[row], move);
        check(p0[row], price);
        check(p1[row], price);
        check(p2[row], price);
        check(p3[row], price);
    }
    std::cout << "All six selected plans passed the shifted curve check\n";
}
