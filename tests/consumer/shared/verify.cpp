#include "cost.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using Session = std::unique_ptr<CostSession, decltype(&cost_destroy)>;

Session create(double coefficient) {
    CostSession* ptr = nullptr;
    require(cost_create(coefficient, &ptr) == CostStatus::ok && ptr, "Create session");
    Session session(ptr, cost_destroy);
#ifdef EXPECT_JIT
    require(cost_uses_jit(ptr) == EXPECT_JIT, "Unexpected compilation mode");
#endif
    return session;
}

void exercise(CostSession* session, double k) {
    constexpr std::size_t n = 17;
    std::array<double, 2*n> x{}, d{}, g{}, h{};
    std::array<double, n> v{};
    for (std::size_t i = 0; i < n; ++i) {
        x[2*i] = 100.0 + static_cast<double>(i);
        x[2*i+1] = static_cast<double>(i)/16;
        d[2*i] = i%2 ? -1.0 : 1.0;
        d[2*i+1] = 0.25;
    }
    const CostInput inputs{x.data(), x.size()}, directions{d.data(), d.size()};
    const CostOutput values{v.data(), v.size()}, gradients{g.data(), g.size()}, products{h.data(), h.size()};
    const auto run = [&] { return cost_batch(session, n, inputs, directions, values, gradients, products); };
    const auto check = [&](std::size_t i) {
        const double a = x[2*i], b = x[2*i+1], da = d[2*i], db = d[2*i+1];
        require(v[i] == a*(1+k*b*b), "Charge");
        require(g[2*i] == 1+k*b*b && g[2*i+1] == 2*k*a*b, "Charge gradient");
        require(h[2*i] == 2*k*b*db && h[2*i+1] == 2*k*(b*da+a*db), "Charge curvature");
    };

    require(cost_batch(session, 0, {}, {}, {}, {}, {}) == CostStatus::ok, "Empty batch");
    require(cost_batch(session, (std::numeric_limits<std::size_t>::max)(), {}, {}, {}, {}, {}) ==
            CostStatus::invalid, "Excessive batch size");
    require(run() == CostStatus::ok, "Successful replay");
    for (std::size_t i = 0; i < n; ++i) check(i);

    require(cost_batch(session, n, inputs, directions, values, gradients, gradients) ==
            CostStatus::invalid, "Overlapping gradients and products");
    require(cost_batch(session, n, {x.data(), x.size()-1}, directions, values, gradients, products) ==
            CostStatus::invalid, "Truncated inputs");
    require(cost_batch(session, n, inputs, {nullptr, d.size()}, values, gradients, products) ==
            CostStatus::invalid, "Null directions");
    for (std::size_t i = 0; i < n; ++i) check(i);

    // One callback throws inside the shared object. Confirm the valid
    // prefix, the invalidated suffix and a successful retry on this session.
    constexpr std::size_t bad = 9;
    const auto saved = x[2*bad+1];
    x[2*bad+1] = -1;
    v.fill(-1);
    g.fill(-1);
    h.fill(-1);
    require(run() == CostStatus::numerical, "Callback error");
    for (std::size_t i = 0; i < bad; ++i) check(i);
    for (std::size_t i = bad; i < n; ++i)
        require(std::isnan(v[i]) && std::isnan(g[2*i]) && std::isnan(g[2*i+1]) &&
                std::isnan(h[2*i]) && std::isnan(h[2*i+1]), "Invalid suffix");
    x[2*bad+1] = saved;
    require(run() == CostStatus::ok, "Replay after callback failure");
    for (std::size_t i = 0; i < n; ++i) check(i);
}
} // namespace

int main() try {
    CostSession* rejected = nullptr;
    require(cost_create(0, &rejected) == CostStatus::invalid && !rejected, "Invalid coefficient");
    require(cost_create(std::numeric_limits<double>::infinity(), &rejected) ==
            CostStatus::invalid && !rejected, "Nonfinite coefficient");
    require(cost_create(1, nullptr) == CostStatus::invalid, "Null session destination");
    require(cost_batch(nullptr, 0, {}, {}, {}, {}, {}) == CostStatus::invalid, "Null session");
    cost_destroy(nullptr);
    auto first = create(0.5);
    {
        auto other = create(0.125);
        exercise(first.get(), 0.5);
        exercise(other.get(), 0.125);
    }
    exercise(first.get(), 0.5);
    std::cout << "Shared consumer passed, JIT " << cost_uses_jit(first.get()) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
