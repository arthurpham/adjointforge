#include <adjointforge/checkpoint.hpp>
#include <adjointforge/custom.hpp>
#include <adjointforge/sparse.hpp>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Data = std::vector<double>;
constexpr std::size_t chunk = 256;
constexpr double discount = 1.0 - 1.0/1048576;
constexpr double target = 0.125;

// Present value of a stream of level payments, recorded in reusable blocks.
af::Function paymentBlock() {
    af::Recorder r;
    r.reserveNodes(3 + 2*chunk);
    const auto payment = r.input(), factor = r.input();
    auto balance = r.input();
    for (std::size_t i = 0; i < chunk; ++i) balance = balance*factor + payment;
    return r.finalizeAndReset(balance);
}

af::Function record(std::size_t steps, bool snapshot) {
    const auto block = paymentBlock();
    af::Recorder r;
    r.reserveNodes(2*steps + 3);
    const auto payment = r.input(), factor = r.constant(discount);
    auto value = payment;
    for (std::size_t i = 0; i < steps/chunk; ++i)
        value = r.call(block, {payment, factor, value})[0];
    for (std::size_t i = 0; i < steps%chunk; ++i) value = value*factor + payment;

    // The existing application supplies a loss and its local derivatives.
    const double scale = 1.0/static_cast<double>(steps + 1);
    const af::CustomUnary loss(
        [scale](double pv) { const double d = scale*pv-target; return 0.5*d*d; },
        [scale](double pv) { return scale*(scale*pv-target); },
        [scale](double) { return scale*scale; });
    const auto result = loss(value);
    return snapshot ? r.finalize(result) : r.finalizeAndReset(result);
}

void check(double value, double expected) {
    if (!(std::abs(value-expected) <= 1e-9*(1.0+std::abs(expected))))
        throw std::runtime_error("Projection differs from the geometric series");
}

void run(std::size_t steps, bool snapshot) {
    const auto f = record(steps, snapshot);
    if (f.nodeCount() != 2*steps + 3 || f.customFunctionCount() != 1)
        throw std::runtime_error("Incorrect projection structure");

    // Construct one plan at a time so their temporary buffers do not overlap.
    const af::SparseJacobian sparse(f);
    const af::CheckpointPlan plan(f);
    if (sparse.nonzeros() != 1 || sparse.columnIndices().front() != 0 || sparse.sweeps() != 1)
        throw std::runtime_error("Incorrect projection dependencies");
    auto first = plan.createWorkspace();
    auto second = plan.createHvpWorkspace();
    Data values(1), entries(sparse.nonzeros()), gradient(1), product(1);
    const Data point{1.5}, direction{-0.75};
    sparse.evaluate(first, point, values, entries);
    const double loss = plan.evaluateHvp(second, point, direction, gradient, product);

    // Independent closed-form derivatives of the normalized present value.
    const double count = static_cast<double>(steps + 1);
    const double slope = -std::expm1(count*std::log(discount))/(count*(1.0-discount));
    const double residual = slope*point[0] - target;
    check(loss, 0.5*residual*residual);
    check(values[0], loss);
    check(gradient[0], slope*residual);
    check(entries.at(0), gradient[0]);
    check(product[0], slope*slope*direction[0]);
    std::cout << std::setprecision(16) << "Nodes " << f.nodeCount() << ", shared map bytes " << plan.mappingBytes()
              << ", gradient scratch bytes " << plan.workspaceBytes()
              << ", HVP scratch bytes " << plan.hvpWorkspaceBytes()
              << "\nLoss " << loss << ", gradient " << gradient[0]
              << ", Hessian-vector product " << product[0] << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    std::size_t steps = 0;
    bool snapshot = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (!steps && option == "--large") steps = 5000000;
        else if (!steps && option == "--smoke") steps = 4099;
        else if (!snapshot && option == "--snapshot") snapshot = true;
        else {
            std::cerr << "Usage: adjointforge_projection [--smoke | --large] [--snapshot]\n";
            return 2;
        }
    }
    run(steps ? steps : 262144, snapshot);
    return 0;
} catch (const std::bad_alloc&) {
    std::cerr << "Insufficient memory for the projection\n";
    return 3;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
