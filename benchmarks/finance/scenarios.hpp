#pragma once

#include "common.hpp"

namespace finance {
// A full repricing of the same book for every scenario and every quote bump.
// The source market stays fixed between repetitions and across methods.
template<class Model>
double bump(const Model& model, const double* market, Size column, double scale = 1.0) {
    std::array<double, Model::columns> x{};
    std::copy_n(market, x.size(), x.begin());
    const double h = model.step(column)*scale;
    x[column] = market[column]+h;
    const auto up = model(x.data());
    x[column] = market[column]-h;
    return (up-model(x.data()))/(2*h);
}

template<class Model>
void scenarios(Config config, const Model& model) {
    const auto start = Clock::now();
    const Size rows = config.smoke ? 35 : Model::rows;
    constexpr Size n = Model::columns;
    Buffer market(rows*n);
    Report report(config, rows, rows, rows*n);
    for (Size i = 0; i < rows; ++i) model.market(i, market.data()+i*n);

    if (config.adjoint()) {
        af::Recorder recorder;
        const auto x = inputs(recorder, n);
        const auto plan = report.plan(recorder.finalizeAndReset(model(x.data())));
        af::ParallelEvaluator pool(plan, config.workers, af::WorkspaceMode::valuesAndGradients, 1);
        report.workspace = pool.workspaceBytes();
        report.measure(start, [&] {
            pool.evaluate(market, rows, report.values, &report.risks);
        });
    } else {
        report.measure(start, [&] {
            for (Size i = 0; i < rows; ++i) {
                const double* x = market.data()+i*n;
                report.values[i] = model(x);
                if (config.derivatives())
                    for (Size j = 0; j < n; ++j) report.risks[i*n+j] = bump(model, x, j);
            }
        });
    }

    for (Size i = 0; i < rows; ++i) {
        const double* x = market.data()+i*n;
        report.checkValue(i, model(x), Model::valueTolerance, 2e-11);
        // Include negative-rate stress, a packed row and the scalar tail.
        if (config.smoke || config.audit || i == 0 || i == 1 || i == rows/2 || i == rows-1) {
            model.check(x);
            if (config.derivatives()) {
                const double scale = config.method == "bumps" ? 0.5 : 1.0;
                for (Size j = 0; j < n; ++j)
                    report.checkRisk(i*n+j, bump(model, x, j, scale), Model::riskTolerance, 3e-6);
            }
        }
    }
    report.emit(market);
}
} // namespace finance
