#pragma once

#include "adjointforge.hpp"
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>

namespace adjointforge {

// Callbacks must be deterministic and safe for concurrent calls. Recording
// retains a shared copy of the rule. Capture any required state by value.
class CustomUnary {
    friend class CustomRegistry;
public:
    using Callback = std::function<double(double)>;

private:
    struct Rule final : detail::CustomRule {
        Callback f, df, ddf;
        Rule(Callback value, Callback first, Callback second)
            : f(std::move(value)), df(std::move(first)), ddf(std::move(second)) {
            if (!f || !df) throw std::invalid_argument("Expected a value and a first derivative");
        }
        double value(double x, double) const override { return f(x); }
        Gradient gradient(double x, double) const override { return {df(x), 0.0}; }
        Hessian hessian(double x, double) const override {
            if (!ddf) throw std::logic_error("Missing custom second derivative");
            return {ddf(x), 0.0, 0.0};
        }
    };
    std::shared_ptr<const detail::CustomRule> rule_;

public:
    CustomUnary(Callback value, Callback first, Callback second = {})
        : rule_(std::make_shared<const Rule>(std::move(value), std::move(first), std::move(second))) {}
    CustomUnary(const CustomUnary&) = default;
    CustomUnary& operator=(const CustomUnary&) = default;

    double operator()(double x) const {
        detail::inputValue(x);
        return detail::checked(rule_->value(x, x));
    }
    Scalar operator()(const Scalar& x) const { return detail::Record::custom(rule_, x, x); }
};

class CustomBinary {
    friend class CustomRegistry;
public:
    using Gradient = detail::CustomRule::Gradient; // dx, dy
    using Hessian = detail::CustomRule::Hessian;   // dxx, dxy, dyy
    using ValueCallback = std::function<double(double, double)>;
    using GradientCallback = std::function<Gradient(double, double)>;
    using HessianCallback = std::function<Hessian(double, double)>;

private:
    struct Rule final : detail::CustomRule {
        ValueCallback f;
        GradientCallback df;
        HessianCallback ddf;
        Rule(ValueCallback value, GradientCallback first, HessianCallback second)
            : f(std::move(value)), df(std::move(first)), ddf(std::move(second)) {
            if (!f || !df) throw std::invalid_argument("Expected a value and a gradient");
        }
        double value(double x, double y) const override { return f(x, y); }
        Gradient gradient(double x, double y) const override { return df(x, y); }
        Hessian hessian(double x, double y) const override {
            if (!ddf) throw std::logic_error("Missing custom Hessian");
            return ddf(x, y);
        }
    };
    std::shared_ptr<const detail::CustomRule> rule_;

public:
    CustomBinary(ValueCallback value, GradientCallback first, HessianCallback second = {})
        : rule_(std::make_shared<const Rule>(std::move(value), std::move(first), std::move(second))) {}
    CustomBinary(const CustomBinary&) = default;
    CustomBinary& operator=(const CustomBinary&) = default;

    double operator()(double x, double y) const {
        detail::inputValue(x);
        detail::inputValue(y);
        return detail::checked(rule_->value(x, y));
    }
    Scalar operator()(const Scalar& x, const Scalar& y) const {
        return detail::Record::custom(rule_, x, y);
    }
};

} // namespace adjointforge
