#include "model.hpp"
#include <adjointforge/optimize.hpp>
#include <adjointforge/second_order.hpp>
#include <adjointforge/compact.hpp>
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/sparse.hpp>
#include <pricing.hpp>

namespace pricing {
Quote priceWithRisk(double cash, double rate) {
    static const auto function = adjointforge::optimize(recordPrice());
    thread_local auto workspace = function.createWorkspace();
    workspace.setInputs({cash, rate});
    function.forward(workspace);
    function.reverse(workspace);
    return {workspace.value(), workspace.gradient(0), workspace.gradient(1)};
}
double rateCurvature(double cash, double rate) {
    static const adjointforge::SecondOrder model(recordPrice());
    thread_local auto workspace = model.createWorkspace();
    std::vector<double> gradient(2), product(2);
    model.evaluate(workspace, {cash, rate}, {0, 1}, gradient, product);
    return product[1];
}
double compactPrice(double cash, double rate) {
    static const adjointforge::ValuePlan plan(recordPrice());
    thread_local auto workspace = plan.createWorkspace();
    double x[] = {cash, rate};
    double value = 0.0;
    plan.evaluateBatch(workspace, {1, {x, 2}, {&value, 1}});
    return value;
}
Quote sparseRisk(double cash, double rate) {
    static const adjointforge::SparseJacobian plan(recordPrice());
    thread_local auto workspace = plan.createWorkspace();
    std::vector<double> values(1), entries(plan.nonzeros());
    plan.evaluate(workspace, {cash, rate}, values, entries);
    return {values[0], entries.at(0), entries.at(1)};
}
Quote checkpointRisk(double cash, double rate) {
    static const adjointforge::CheckpointPlan plan(recordPrice(), 2);
    thread_local auto workspace = plan.createWorkspace();
    const double x[] = {cash, rate};
    double value{}, gradient[2]{};
    plan.evaluateBatch(workspace, {1, {x, 2}, {&value, 1}}, {gradient, 2});
    return {value, gradient[0], gradient[1]};
}
} // namespace pricing
