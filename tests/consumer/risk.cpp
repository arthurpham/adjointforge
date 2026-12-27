#include "model.hpp"
#include <adjointforge/optimize.hpp>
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
} // namespace pricing
