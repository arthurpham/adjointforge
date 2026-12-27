#include "pricing.hpp"
#include <adjointforge/cache.hpp>
#include <adjointforge/second_order.hpp>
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
    af::AcceleratorCache plans{1};
    explicit Impl(const Bytes& data)
        : function(af::deserialize(data, {1000, 3, 1, 20000})) {
        if (function.inputCount() != 3 || function.outputCount() != 1)
            throw std::invalid_argument("Wrong cash flow model dimensions");
    }
};

struct Session::Impl {
    af::Accelerator plan;
    af::BatchWorkspace batch;
    af::SecondOrder model;
    af::SecondOrderWorkspace scratch;
    std::vector<double> input, gradient, product;
    const std::vector<double> direction{0, 0, 1};

    Impl(const af::Function& f, af::AcceleratorCache& cache)
        : plan(cache.get(f, af::Backend::automatic, af::Compilation::jit)),
          batch(plan.createWorkspace()), model(f), scratch(model.createWorkspace()),
          input(3), gradient(3), product(3) {}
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

RateRisk Session::rateRisk(double first, double second, double rate) {
    auto& s = *state_;
    s.input[0] = first;
    s.input[1] = second;
    s.input[2] = rate;
    const double price = s.model.evaluate(s.scratch, s.input, s.direction, s.gradient, s.product);
    return {price, s.gradient[2], s.product[2]};
}
} // namespace pricing
