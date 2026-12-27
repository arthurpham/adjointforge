#include "pricing.hpp"
#include <adjointforge/cache.hpp>
#include <adjointforge/hvp.hpp>
#include <adjointforge/serialization.hpp>
#include <stdexcept>
#include <utility>

namespace pricing {
namespace af = adjointforge;

Bytes recordPortfolio() {
    af::Recorder r;
    auto first = r.input(), second = r.input(), rate = r.input();
    return af::serialize(r.finalize(first * exp(-rate) + second * exp(-2.0 * rate)));
}

struct Portfolio::Impl {
    af::Function function;
    af::AcceleratorCache plans{2};
    explicit Impl(const Bytes& data)
        : function(af::deserialize(data, {1000, 3, 1, 20000})) {
        if (function.inputCount() != 3 || function.outputCount() != 1)
            throw std::invalid_argument("Wrong cash flow model dimensions");
    }
};

struct Session::Impl {
    af::Accelerator plan;
    af::BatchWorkspace batch;
    af::HvpAccelerator hvp;
    af::HvpWorkspace scratch;

    Impl(const af::Function& f, af::AcceleratorCache& cache)
        : plan(cache.get(f, af::Backend::automatic, af::Compilation::jit)),
          batch(plan.createWorkspace()),
          hvp(cache.getHvp(f, af::Backend::automatic, af::Compilation::jit)),
          scratch(hvp.createWorkspace()) {}
};

Portfolio::Portfolio(const Bytes& data) : model_(std::make_shared<Impl>(data)) {}
Session Portfolio::makeSession() const {
    return Session(std::make_unique<Session::Impl>(model_->function, model_->plans));
}
Session::Session(std::unique_ptr<Impl> state) : state_(std::move(state)) {}
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;
Session::~Session() = default;
bool Session::compiled() const { return state_->plan.compiled(); }

void Session::evaluate(const std::vector<double>& inputs, std::vector<double>& prices,
                       std::vector<double>& gradients) {
    state_->plan.evaluate(state_->batch, inputs, prices.size(), prices, &gradients);
}

void Session::evaluateHvp(const std::vector<double>& inputs, const std::vector<double>& shocks,
                          std::vector<double>& prices, std::vector<double>& gradients,
                          std::vector<double>& products) {
    state_->hvp.evaluate(state_->scratch, inputs, shocks, prices.size(), prices, gradients, products);
}

RateRisk Session::rateRisk(double first, double second, double rate) {
    const double point[]{first, second, rate}, direction[]{0, 0, 1};
    double price{}, gradient[3]{}, product[3]{};
    const af::BatchView row{1, {point, 3}, {&price, 1}};
    state_->hvp.evaluate(state_->scratch, row, {direction, 3}, {gradient, 3}, {product, 3});
    return {price, gradient[2], product[2]};
}
} // namespace pricing
