#include "model.hpp"
#include <adjointforge/optimize.hpp>
#include <adjointforge/second_order.hpp>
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
} // namespace pricing
