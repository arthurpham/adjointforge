#include <adjointforge/adjointforge.hpp>
#include <adjointforge/second_order.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
constexpr std::size_t years = 30;

// Signed face amounts and annual coupon rates for three fixed-rate bonds.
std::array<double, years> cashFlows() {
    struct Bond { std::size_t maturity; double face, coupon; };
    std::array<double, years> cash{};
    for (auto bond : {Bond{5, 1000, 0.03}, Bond{10, -800, 0.04}, Bond{30, 500, 0.045}}) {
        for (std::size_t i = 0; i < bond.maturity; ++i) cash[i] += bond.face * bond.coupon;
        cash[bond.maturity - 1] += bond.face;
    }
    return cash;
}

af::Function portfolio() {
    af::Recorder recorder;
    std::array<af::Scalar, years> forward;
    for (auto& rate : forward) rate = recorder.input();
    const auto cash = cashFlows();
    af::Scalar pv = 0.0;
    for (std::size_t i = years; i-- > 0;)
        pv = (pv + cash[i]) / (1.0 + forward[i]);
    return recorder.finalize(pv);
}

void check(double actual, double expected, const char* message) {
    if (!(std::abs(actual - expected) <= 1e-10 * (1.0 + std::abs(expected))))
        throw std::runtime_error(message);
}

// Price the payments in chronological order, differentiating their discount
// factors directly. Each pair of rates affects only payments after both dates.
void validate(const Buffer& rates, const Buffer& direction, double value,
              const Buffer& gradient, const Buffer& product, const Buffer& matrix) {
    auto tail = cashFlows();
    double df = 1.0;
    for (std::size_t i = 0; i < years; ++i) {
        df /= 1.0 + rates[i];
        tail[i] *= df;
    }
    for (std::size_t i = years - 1; i > 0; --i) tail[i - 1] += tail[i];
    check(value, tail.front(), "Price mismatch");
    for (std::size_t i = 0; i < years; ++i) {
        check(gradient[i], -tail[i] / (1.0 + rates[i]), "Gradient mismatch");
        double hv = 0.0;
        for (std::size_t j = 0; j < years; ++j) {
            const double hij = (i == j ? 2.0 : 1.0) * tail[(std::max)(i, j)]
                             / ((1.0 + rates[i]) * (1.0 + rates[j]));
            check(matrix[i * years + j], hij, "Hessian mismatch");
            hv += hij * direction[j];
        }
        check(product[i], hv, "Hessian-vector product mismatch");
    }
}

template<class Work>
double measure(const std::vector<Buffer>& curves, std::size_t samples, Work work) {
    using Clock = std::chrono::steady_clock;
    Buffer times(samples);
    double checksum = 0;
    for (auto& time : times) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < curves.size(); ++i)
            checksum += work(curves[i], i % years);
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        time = elapsed.count() / static_cast<double>(curves.size());
    }
    std::sort(times.begin(), times.end());
    std::cout << std::setw(13) << times[samples / 2] << " us/curve    checksum " << checksum << '\n';
    return times[samples / 2];
}

void benchmark(bool smoke) {
    const std::size_t samples = smoke ? 1 : 7;
    std::vector<Buffer> curves(smoke ? 2 : 64, Buffer(years));
    Buffer direction(years), gradient(years), product(years), matrix(years * years);
    for (std::size_t i = 0; i < years; ++i) {
        const double t = static_cast<double>(i) / (years - 1);
        direction[i] = 0.0001 * (1.0 - 2.0 * t); // +1 bp short end to -1 bp long end.
        for (std::size_t j = 0; j < curves.size(); ++j)
            curves[j][i] = 0.02 + 0.025 * t + 0.03 * std::sin(0.25 * static_cast<double>(j));
    }
    const auto f = portfolio();
    af::SecondOrder model(f);
    auto w = model.createWorkspace();
    std::cout << "Forward rates " << years << ", nodes " << f.nodeCount()
              << ", curves per sample " << curves.size() << ", samples " << samples << '\n';
    for (std::size_t i = 0; i < curves.size(); ++i) {
        const auto missing = std::numeric_limits<double>::quiet_NaN();
        std::fill(gradient.begin(), gradient.end(), missing);
        std::fill(product.begin(), product.end(), missing);
        std::fill(matrix.begin(), matrix.end(), missing);
        const auto pv = model.evaluate(w, curves[i], direction, gradient, product);
        model.hessian(w, curves[i], matrix);
        validate(curves[i], direction, pv, gradient, product, matrix);
        if (i == 0) {
            const auto first = std::inner_product(direction.begin(), direction.end(), gradient.begin(), 0.0);
            const auto second = std::inner_product(direction.begin(), direction.end(), product.begin(), 0.0);
            std::cout << std::setprecision(10) << "Base PV " << pv << ", first-order change "
                      << first << ", second-order correction " << 0.5 * second << '\n';
        }
    }

    std::cout << std::fixed << std::setprecision(4) << "One HVP     ";
    const double hv = measure(curves, samples, [&](const Buffer& rates, std::size_t k) {
        model.evaluate(w, rates, direction, gradient, product);
        return product[k];
    });
    std::cout << "Full Hessian";
    const double dense = measure(curves, samples, [&](const Buffer& rates, std::size_t k) {
        model.hessian(w, rates, matrix);
        return matrix[k * years + k];
    });
    if (hv > 0) std::cout << "Full Hessian / one HVP time ratio " << dense / hv << "x\n";
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_second_order_benchmark [--smoke]\n";
        return 2;
    }
    benchmark(smoke);
}
