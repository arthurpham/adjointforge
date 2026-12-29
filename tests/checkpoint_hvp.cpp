#include <adjointforge/checkpoint.hpp>
#include <adjointforge/second_order.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Data = std::vector<double>;
using Invalid = std::invalid_argument;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}
template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a checkpoint HVP error");
}

void narrow() {
    af::Recorder r;
    const auto x = r.input();
    auto z = af::fma(x,x,x);
    for (unsigned i = 0; i < 100000; ++i) z = -z;
    const auto f = r.finalize(z);
    const af::CheckpointPlan plan(f);
    check(plan.hvpWorkspaceBytes() == 2*plan.workspaceBytes(), "Redundant path map");
    check(plan.hvpWorkspaceBytes() + plan.mappingBytes() < af::SecondOrder(f).workspaceBytes()/20,
          "Long chain memory budget");
    auto w = plan.createHvpWorkspace();
    Data g(1), h(1);
    const auto y = plan.evaluateHvp(w, {3}, {4}, g, h);
    check(y == 12 && g[0] == 7 && h[0] == 8, "Recycled triple operand");
    auto dual = plan.valuePlan().createJvpWorkspace();
    plan.valuePlan().evaluateJvp(dual, {3}, {4}, g, h);
    check(g[0] == 12 && h[0] == 28, "Shared value plan");
}

void paths() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto root = af::sqrt(x), z = root + 1.0;
    auto value = af::select(x > 0.0, root, y*y);
    for (int i = 0; i < 19; ++i)
        value = af::select(y > root, value, root);
    const auto f = r.finalize({root, value, (af::max)(y,z), z-z, z/z, af::atan2(z,z)});
    for (unsigned block : {0, 1, 3, 10, 1000}) {
        const af::CheckpointPlan plan(f, block);
        check(plan.hvpWorkspaceBytes() == 2*plan.workspaceBytes() + (f.nodeCount()+7)/8 + 3,
              "Derivative and branch bits");
        auto w = plan.createHvpWorkspace();
        Data gradient(2), product(2);
        auto evaluate = [&](double a, double b, std::size_t k) {
            return plan.evaluateHvp(w, {a,b}, {4,3}, gradient, product, k);
        };
        check(evaluate(0, 2, 1) == 4 && gradient == Data{0,4} && product == Data{0,6},
              "Inactive root path");
        check(evaluate(4, 1, 1) == 2 && gradient == Data{0.25,0} && product == Data{-0.125,0},
              "Branch reuse");
        check(evaluate(0, 1, 2) == 1 && gradient == Data{0,1} && product == Data{0,0},
              "First on a tie");
        for (std::size_t k : {3, 4, 5}) {
            evaluate(0, 1, k);
            check(gradient == Data{0,0} && product == Data{0,0}, "Cancelling derivative");
        }
        rejects<std::domain_error>([&] { evaluate(0, 2, 0); });
        for (double d : gradient) check(std::isnan(d), "Invalid gradient");
        for (double d : product) check(std::isnan(d), "Invalid HVP");
        rejects<std::domain_error>([&] { evaluate(-1, 2, 1); });
        check(evaluate(0, 2, 1) == 4 && product == Data{0,6}, "Recovery");
    }
}

void batches() {
    af::Recorder r;
    const auto x = r.input();
    const af::CheckpointPlan plan(r.finalize({af::pow(x, 1.5), x*x}), 1);
    auto w = plan.createHvpWorkspace();
    Data inputs{4, 0, 16}, directions{2, 1, 3}, prices(3), gradient(3), product(3);
    const af::BatchView batch{3, {inputs.data(), 3}, {prices.data(), 3}};
    auto run = [&] {
        plan.evaluateBatchHvp(w, batch, {directions.data(), 3}, {gradient.data(), 3}, {product.data(), 3});
    };
    auto failed = [&] {
        check(prices[0] == 8 && gradient[0] == 3 && product[0] == 0.75, "Lost prefix");
        for (unsigned i : {1, 2})
            check(std::isnan(prices[i]) && std::isnan(gradient[i]) && std::isnan(product[i]),
                  "Stale failed row");
    };
    rejects<std::domain_error>(run); // first derivative at zero exists, second does not
    failed();
    inputs[1] = 4;
    directions[1] = missing;
    rejects<std::domain_error>(run);
    failed();
    directions[1] = 1;
    run();
    check(prices == Data{8,8,64} && gradient == Data{3,3,6} && product == Data{0.75,0.375,0.5625},
          "Recovered second derivatives");
    inputs[1] = 2;
    directions[1] = 1e308;
    rejects<std::overflow_error>([&] {
        plan.evaluateBatchHvp(w, inputs, directions, 3, prices, gradient, product, 1);
    });
    check(prices[0] == 16 && gradient[0] == 8 && product[0] == 4 && std::isnan(product[2]),
          "Overflow suffix");
}

void preflight() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize(x*x);
    const af::CheckpointPlan plan(f);
    auto old = plan.createHvpWorkspace();
    auto w = std::move(old);
    auto other = af::CheckpointPlan(f).createHvpWorkspace();
    Data g{11}, h{12}, y{13};
    rejects<Invalid>([&] { plan.evaluateHvp(old, {1}, {1}, g, h); });
    rejects<Invalid>([&] { plan.evaluateHvp(other, {1}, {1}, g, h); });
    rejects<Invalid>([&] { plan.evaluateHvp(w, {1}, {1}, g, g); });
    rejects<Invalid>([&] { plan.evaluateHvp(w, {1}, g, g, h); });
    rejects<Invalid>([&] { plan.evaluateHvp(w, {1}, {}, g, h); });
    rejects<std::out_of_range>([&] { plan.evaluateHvp(w, {1}, {1}, g, h, 1); });
    rejects<std::domain_error>([&] { plan.evaluateHvp(w, {1}, {missing}, g, h); });
    rejects<std::domain_error>([&] { plan.evaluateHvp(w, {missing}, {1}, g, h); });
    rejects<Invalid>([&] { plan.evaluateBatchHvp(w, {1}, {1}, 1, y, g, y); });
    rejects<Invalid>([&] { plan.evaluateBatchHvp(w, {1}, {1}, 2, y, g, h); });
    check(g[0] == 11 && h[0] == 12 && y[0] == 13, "Changed vector on preflight");

    Data storage(10, 23);
    auto p = storage.data();
    const af::BatchView batch{2, {p, 2}, {p+2, 2}};
    rejects<Invalid>([&] { plan.evaluateBatchHvp(w, batch, {p, 2}, {p+4, 2}, {p+5, 2}); });
    rejects<Invalid>([&] { plan.evaluateBatchHvp(w, batch, {p+1, 2}, {p+4, 2}, {p+6, 2}); });
    rejects<Invalid>([&] { plan.evaluateBatchHvp(w, batch, {p, 2}, {p+4, 2}, {nullptr, 2}); });
    rejects<std::length_error>([&] {
        plan.evaluateBatchHvp(w, {(std::numeric_limits<std::size_t>::max)(), {}, {}}, {}, {}, {});
    });
    plan.evaluateBatchHvp(w, {0, {}, {}}, {}, {}, {});
    check(storage == Data(10, 23), "Changed raw view on preflight");
}
} // namespace

int main() {
    narrow();
    paths();
    batches();
    preflight();
}
