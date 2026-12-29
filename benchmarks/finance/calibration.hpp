#pragma once

#include "common.hpp"

namespace finance {
namespace calibration {
constexpr Size parameters = 6, columns = parameters+6;
using Coefficients = std::array<double, parameters>;
constexpr Coefficients truth{0.12, -0.095, 0.065, 0.04, -0.085, 0.16};

struct Quote {
    double expiry, tenor, forward, strike, annuity, target;

    Coefficients features() const {
        const double x = (expiry-5.0)/4.0, y = (tenor-8.0)/7.0;
        const double z = (strike-forward)/(0.016*std::sqrt(expiry));
        return {1, x, y, x*y, z, z*z};
    }

    // Independent Bachelier price and analytic vega times d(vol)/d(beta).
    double analytic(const Coefficients& beta, double* jacobian = nullptr) const {
        const auto basis = features();
        double exponent = 0;
        for (Size k = 0; k < parameters; ++k) exponent += beta[k]*basis[k];
        const double width = 0.008*std::exp(exponent)*std::sqrt(expiry);
        const double d = (forward-strike)/width;
        const double density = 0.39894228040143268*std::exp(-0.5*d*d);
        if (jacobian)
            for (Size k = 0; k < parameters; ++k)
                jacobian[k] = annuity*width*density*basis[k];
        return annuity*((forward-strike)*0.5*std::erfc(-d/std::sqrt(2.0))+width*density);
    }

    void context(double* x) const {
        const auto b = features();
        x[0] = b[1];
        x[1] = b[2];
        x[2] = b[4];
        x[3] = std::sqrt(expiry);
        x[4] = forward-strike;
        x[5] = annuity;
    }
};

inline std::vector<Quote> grid(bool smoke) {
    std::vector<Quote> quotes;
    for (int e = 1; e <= 9; e += smoke ? 4 : 1) {
        for (int t : {1, 2, 3, 5, 7, 10, 15}) {
            if (smoke && t != 1 && t != 5 && t != 15) continue;
            const double forward = 0.021+0.001*(e-5)/4+0.002*(t-8)/7;
            double annuity = 0;
            for (int i = 1; i <= t; ++i) annuity += std::exp(-0.021*(e+i));
            for (int k = -4; k <= 4; k += smoke ? 2 : 1) {
                const double strike = forward+0.004*std::sqrt(e)*k;
                Quote q{double(e), double(t), forward, strike, annuity, 0};
                q.target = q.analytic(truth);
                quotes.push_back(q);
            }
        }
    }
    return quotes;
}

template<class T>
T premium(const T* beta) {
    using std::exp;
    const auto* c = beta+parameters;
    const T& x = c[0];
    const T& y = c[1];
    const T& z = c[2];
    const T exponent = beta[0]+beta[1]*x+beta[2]*y+beta[3]*x*y+beta[4]*z+beta[5]*z*z;
    const T width = 0.008*exp(exponent)*c[3], d = c[4]/width;
    return c[5]*(c[4]*af::normal_cdf(d)+width*af::normal_pdf(d));
}

// Solve (J'J + lambda I) step = J'(target - model) by Cholesky factorization.
inline void update(Coefficients& beta, const std::vector<Quote>& quotes, const Report& result) {
    std::array<Coefficients, parameters> a{};
    Coefficients rhs{};
    for (Size i = 0; i < quotes.size(); ++i) {
        const auto* jac = result.risks.data()+i*parameters;
        for (Size j = 0; j < parameters; ++j) {
            rhs[j] += jac[j]*(quotes[i].target-result.values[i]);
            for (Size k = 0; k <= j; ++k) a[j][k] += jac[j]*jac[k];
        }
    }
    for (Size j = 0; j < parameters; ++j) {
        a[j][j] += 1e-10;
        for (Size k = 0; k <= j; ++k) {
            for (Size h = 0; h < k; ++h) a[j][k] -= a[j][h]*a[k][h];
            if (k == j) {
                if (!(a[j][j] > 0)) throw std::runtime_error("Singular calibration system");
                a[j][j] = std::sqrt(a[j][j]);
            } else {
                a[j][k] /= a[k][k];
                rhs[j] -= a[j][k]*rhs[k];
            }
        }
        rhs[j] /= a[j][j];
    }
    for (Size j = parameters; j-- > 0;) {
        for (Size k = j+1; k < parameters; ++k) rhs[j] -= a[k][j]*rhs[k];
        rhs[j] /= a[j][j];
        beta[j] += rhs[j];
    }
}

inline void run(Config config) {
    const auto start = Clock::now();
    const auto quotes = grid(config.smoke);
    const Size rows = quotes.size();
    Report report(config, rows, rows, parameters*rows);
    Coefficients beta{};
    Buffer x(rows*columns);
    for (Size i = 0; i < rows; ++i) quotes[i].context(x.data()+i*columns+parameters);
    const auto fit = [&](auto reprice) {
        report.measure(start, [&] {
            beta.fill(0.0);
            for (Size iteration = 0; iteration < 6; ++iteration) {
                reprice();
                update(beta, quotes, report);
            }
            reprice();
        });
    };
    if (config.adjoint()) {
        af::Recorder recorder;
        const auto variables = inputs(recorder, columns);
        const auto plan = report.plan(recorder.finalizeAndReset(premium(variables.data())));
        af::ParallelEvaluator pool(plan, config.workers, af::WorkspaceMode::valuesAndGradients, 1);
        report.workspace = pool.workspaceBytes();
        Buffer gradient(x.size());
        fit([&] {
            for (Size i = 0; i < rows; ++i) std::copy(beta.begin(), beta.end(), x.data()+i*columns);
            pool.evaluate(x, rows, report.values, &gradient);
            for (Size i = 0; i < rows; ++i)
                std::copy_n(gradient.data()+i*columns, parameters, report.risks.data()+i*parameters);
        });
    } else {
        fit([&] {
            for (Size i = 0; i < rows; ++i) {
                double* jac = report.risks.data()+i*parameters;
                if (config.method == "analytic") {
                    report.values[i] = quotes[i].analytic(beta, jac);
                } else {
                    auto* p = x.data()+i*columns;
                    std::copy(beta.begin(), beta.end(), p);
                    report.values[i] = premium(p);
                    constexpr double h = 1e-5;
                    for (Size j = 0; j < parameters; ++j) {
                        p[j] = beta[j]+h;
                        const double up = premium(p);
                        p[j] = beta[j]-h;
                        jac[j] = (up-premium(p))/(2*h);
                        p[j] = beta[j];
                    }
                }
            }
        });
    }

    for (Size j = 0; j < parameters; ++j)
        requireClose("Fitted coefficient", beta[j], truth[j], 1e-10);
    Buffer market;
    for (Size i = 0; i < rows; ++i) {
        const auto& q = quotes[i];
        Coefficients expected{};
        q.analytic(truth, expected.data());
        report.checkValue(i, q.target, 2e-12);
        for (Size j = 0; j < parameters; ++j)
            report.checkRisk(i*parameters+j, expected[j], 2e-10);
        if (config.audit)
            market.insert(market.end(), {q.expiry, q.tenor, q.forward, q.strike, q.annuity, q.target});
    }
    report.emit(market, Buffer(beta.begin(), beta.end()));
}
} // namespace calibration
} // namespace finance
