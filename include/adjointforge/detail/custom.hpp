#pragma once

#include <memory>
#include <unordered_map>

namespace adjointforge::detail {

// Rules are immutable and may be shared by recordings, snapshots and plans.
// A unary rule uses the same slot twice and supplies zero y partials.
struct CustomRule {
    struct Gradient { double dx, dy; };
    struct Hessian { double dxx, dxy, dyy; };

    virtual ~CustomRule() = default;
    virtual double value(double x, double y) const = 0;
    virtual Gradient gradient(double x, double y) const = 0;
    virtual Hessian hessian(double x, double y) const = 0;
};

using CustomRules = std::unordered_map<const CustomRule*, std::shared_ptr<const CustomRule>>;

} // namespace adjointforge::detail
