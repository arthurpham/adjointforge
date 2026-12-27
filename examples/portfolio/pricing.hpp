#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace pricing {
using Bytes = std::vector<std::uint8_t>;
Bytes recordPortfolio();

struct RateRisk {
    double price;
    double slope;
    double curvature;
};

// Load each model version once. Create one session per concurrent caller.
class Session;
class Portfolio {
    struct Impl;
    std::shared_ptr<Impl> model_;
public:
    explicit Portfolio(const Bytes& data);
    Session makeSession() const;
};

class Session {
    friend class Portfolio;
    struct Impl;
    std::unique_ptr<Impl> state_;
    explicit Session(std::unique_ptr<Impl>);
public:
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;
    ~Session();
    bool compiled() const;
    // Each input row is [cash at year one, cash at year two, annual rate].
    void evaluate(const std::vector<double>& inputs, std::vector<double>& prices,
                  std::vector<double>& gradients);
    // Shocks and products use the same three columns as inputs and gradients.
    void evaluateHvp(const std::vector<double>& inputs, const std::vector<double>& shocks,
                     std::vector<double>& prices, std::vector<double>& gradients,
                     std::vector<double>& products);
    RateRisk rateRisk(double first, double second, double rate);
};
} // namespace pricing
