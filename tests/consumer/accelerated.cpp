#include <adjointforge/parallel.hpp>
#include <adjointforge/reduction.hpp>
#include <adjointforge/hvp.hpp>
#include <adjointforge/serialization.hpp>
#include <adjointforge/cache.hpp>
#include <adjointforge/tuning.hpp>
#include <cmath>
#include <cstdint>
#include <vector>
#include <iostream>
#include <exception>

int main() try {
    adjointforge::Recorder recorder;
    auto x = recorder.input();
    const auto f = adjointforge::deserialize(adjointforge::serialize(recorder.finalize(x * x)));
    adjointforge::AcceleratorCache cache(2);
    const auto a = cache.get(f, adjointforge::Backend::automatic, adjointforge::Compilation::jit);
#ifdef EXPECT_JIT
    if (a.compiled() != static_cast<bool>(EXPECT_JIT)) return 2;
#endif
    auto scratch = cache.get(f, adjointforge::Backend::automatic,
                             adjointforge::Compilation::jit).createWorkspace();
    if (cache.stats().hits != 1) return 7;
    std::vector<double> inputs(17, 3.0), values(17), gradients(17);
    const auto hvp = cache.getHvp(f, adjointforge::Backend::automatic,
                                  adjointforge::Compilation::jit);
    auto hw = cache.getHvp(f, adjointforge::Backend::automatic,
                           adjointforge::Compilation::jit).createWorkspace();
    if (cache.stats().hits != 2 || cache.stats().entries != 2) return 11;
    cache.clear();
    std::vector<double> products(17);
    std::vector<double> matrix(1);
    hvp.hessian(hw, {4}, matrix);
    if (matrix.front() != 2) return 9;
    hvp.evaluate(hw, inputs, inputs, 17, values, gradients, products);
    if (products.front() != 6 || products.back() != 6 || hvp.compiledHvp() != a.compiled()) return 8;
    adjointforge::ParallelHvpEvaluator curvature(hvp, 2, 1);
    const std::vector<double> directions(17, -2.0);
    curvature.evaluate(inputs, directions, inputs.size(), values, gradients, products);
    for (std::size_t i = 0; i < inputs.size(); ++i)
        if (values[i] != 9.0 || gradients[i] != 6.0 || products[i] != -4.0) return 10;
    a.evaluate(scratch, inputs, 17, values, &gradients);
    if (values.front() != 9.0 || gradients.back() != 6.0) return 4;
    adjointforge::ParallelEvaluator pool(a, 2, adjointforge::WorkspaceMode::valuesAndGradients, 1);
    inputs.assign(17, 4.0);
    pool.evaluate(inputs, inputs.size(), values, &gradients);
    for (std::size_t i = 0; i < inputs.size(); ++i)
        if (values[i] != 16.0 || gradients[i] != 8.0) return 1;
    const std::vector<double> weights(inputs.size(), -2.0);
    pool.evaluateVjp(inputs, inputs.size(), values, weights, gradients);
    if (gradients.front() != -16.0 || gradients.back() != -16.0) return 3;
    const double data[] = {3.0, 4.0};
    double prices[2]{}, risk[2]{};
    const adjointforge::BatchView batch{2, {data, 2}, {prices, 2}};
    std::cout << "Local array byte offsets modulo 8 = "
              << reinterpret_cast<std::uintptr_t>(data) % 8 << " "
              << reinterpret_cast<std::uintptr_t>(prices) % 8 << " "
              << reinterpret_cast<std::uintptr_t>(risk) % 8 << std::endl;
    pool.evaluateVjp(batch, batch.inputs, {risk, 2});
    if (prices[0] != 9.0 || prices[1] != 16.0 || risk[0] != 18.0 || risk[1] != 32.0) return 5;
    adjointforge::LoopReducer reducer(a, 1, {3, 2, 0});
    double total = 0, delta = 0;
    reducer.reduce(17, {data, 1}, {}, {{&total, 1}, {&delta, 1}});
    if (total != 153.0 || delta != 102.0) return 30;
    adjointforge::Aggregation fields;
    fields.addSquare(0);
    fields.addCumulativeCounts(0, {8.0, 9.0});
    adjointforge::LoopReducer aggregate(a, 0, {}, fields);
    double stats[3]{};
    aggregate.reduce(2, {}, {data, 2}, {{stats, 3}});
    if (stats[0] != 337 || stats[1] != 0 || stats[2] != 1) return 31;
    const auto tuned = adjointforge::tuneHvp(f, inputs, inputs, inputs.size());
    auto trial = tuned.plan.createWorkspace();
    tuned.plan.evaluate(trial, inputs, inputs, inputs.size(), values, gradients, products);
    if (tuned.timings.empty() || products.back() != 8.0) return 12;
    const auto directional = cache.getJvp(f, adjointforge::Backend::automatic,
                                          adjointforge::Compilation::jit);
    auto dw = cache.getJvp(f, adjointforge::Backend::automatic,
                           adjointforge::Compilation::jit).createWorkspace();
    if (cache.stats().hits != 1 || directional.compiledJvp() != a.compiled()) return 13;
    directional.evaluate(dw, inputs, inputs, inputs.size(), values, products);
    if (values.front() != 16 || products.back() != 32) return 14;
    const auto opt = adjointforge::MathMode::vectorExp;
    const auto packed = cache.get(f, adjointforge::Backend::automatic,
                                   adjointforge::Compilation::jit, opt);
    if (packed.mathMode() != opt || directional.mathMode() != adjointforge::MathMode::standard)
        return 15;
    const adjointforge::SparseJacobian sparse(recorder.finalize({x, x*x, 2.0*x}));
    adjointforge::ParallelSparseJacobian parallel(sparse, 2);
    std::vector<double> levels(3), entries(sparse.nonzeros());
    parallel.evaluate({3.0}, levels, entries);
    if (parallel.workers() != 2 || levels != std::vector<double>{3,9,6} ||
        entries != std::vector<double>{1,6,2}) return 16;

    const auto model = recorder.finalize(adjointforge::normal_cdf(adjointforge::log(x)) +
                                         adjointforge::normal_pdf(adjointforge::log1p(x)));
    const auto math = cache.get(model, adjointforge::Backend::automatic,
                                adjointforge::Compilation::jit, adjointforge::MathMode::vectorMath);
    if (math.mathMode() != adjointforge::MathMode::vectorMath) return 17;
    auto work = math.createWorkspace();
    for (std::size_t i = 0; i < inputs.size(); ++i)
        inputs[i] = 0.125 * (1.0 + static_cast<double>(i));
    math.evaluate(work, inputs, inputs.size(), values, &gradients);
    const auto density = [](double z) { return 0.39894228040143267794 * std::exp(-0.5*z*z); };
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const double point = inputs[i], u = std::log(point), v = std::log1p(point);
        const double price = 0.5*std::erfc(-u/std::sqrt(2.0)) + density(v);
        const double delta = density(u)/point - v*density(v)/(1.0 + point);
        if (!(std::abs(values[i]-price) <= 1e-13 && std::abs(gradients[i]-delta) <= 1e-13))
            return 18;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Installed acceleration consumer failed with " << e.what() << '\n';
    return 6;
}
