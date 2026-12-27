#include <adjointforge/adjointforge.hpp>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace {
namespace af = adjointforge;
constexpr std::size_t count = 32;
using Curve = std::array<double, count>;

// Each quarterly payment uses its own continuously compounded zero rate.
template<class Rates>
auto price(const Rates& rates) {
    using std::exp;
    auto pv = exp(-0.25 * rates[0]);
    for (std::size_t i = 1; i < count; ++i) {
        const double cash = i + 1 == count ? 101.0 : 1.0;
        pv += cash * exp((-0.25 * static_cast<double>(i + 1)) * rates[i]);
    }
    return pv;
}

af::Function record() {
    af::Recorder recorder;
    std::vector<af::Scalar> rates;
    rates.reserve(count);
    for (std::size_t i = 0; i < count; ++i) rates.push_back(recorder.input());
    return recorder.finalize(price(rates));
}

Curve differences(Curve rates) {
    Curve gradient{};
    constexpr double h = 1e-5;
    for (std::size_t i = 0; i < count; ++i) {
        const double x = rates[i];
        rates[i] = x + h;
        const double upper = price(rates);
        rates[i] = x - h;
        gradient[i] = (upper - price(rates)) / (2 * h);
        rates[i] = x;
    }
    return gradient;
}

void check(double actual, double expected, double tolerance) {
    if (!(std::abs(actual - expected) <= tolerance * (1.0 + std::abs(expected))))
        throw std::runtime_error("Benchmark validation failed");
}

template<class Work>
void time_case(const char* label, std::size_t repetitions, Work work) {
    using Clock = std::chrono::steady_clock;
    double checksum = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < repetitions; ++i) checksum += work(i);
    const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
    std::cout << std::left << std::setw(28) << label << std::right << std::fixed
              << std::setprecision(1) << std::setw(10)
              << elapsed.count() / static_cast<double>(repetitions) << " ns/op"
              << "   checksum " << std::setprecision(8) << checksum << '\n';
}
} // namespace

int main(int argc, char** argv) {
    std::size_t runs = 10000;
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, runs);
        if (argc != 2 || parsed.ec != std::errc{} || parsed.ptr != end || !runs) {
            std::cerr << "Usage: adjointforge_benchmark [positive-iteration-count]\n";
            return 2;
        }
    }

    const auto f = record();
    auto w = f.createWorkspace();
    std::array<Curve, 128> curves{};
    auto forward = [&](const Curve& curve) {
        w.setInputs(curve.data(), curve.size());
        f.forward(w);
        return w.value();
    };
    for (std::size_t i = 0; i < curves.size(); ++i) {
        auto& curve = curves[i];
        for (std::size_t j = 0; j < count; ++j)
            curve[j] = 0.0001 * static_cast<double>(i + 3 * j) - 0.005;
        check(forward(curve), price(curve), 1e-12);
        f.reverse(w);
        const auto fd = differences(curve);
        for (std::size_t j = 0; j < count; ++j) check(w.gradient(j), fd[j], 1e-8);
    }

    std::cout << runs << " iterations, " << f.inputCount() << " rates, "
              << f.nodeCount() << " nodes, " << 8 * sizeof(void*) << "-bit\n";
    time_case("record + finalize", runs, [](std::size_t) {
        return static_cast<double>(record().nodeCount());
    });
    time_case("native price", runs, [&](std::size_t i) {
        return price(curves[i % curves.size()]);
    });
    time_case("prepared forward", runs, [&](std::size_t i) {
        return forward(curves[i % curves.size()]);
    });
    time_case("prepared forward + reverse", runs, [&](std::size_t i) {
        double result = forward(curves[i % curves.size()]);
        f.reverse(w);
        for (std::size_t j = 0; j < count; ++j) result += w.gradient(j);
        return result;
    });
    time_case("native price + differences", runs, [&](std::size_t i) {
        const auto& curve = curves[i % curves.size()];
        double result = price(curve);
        for (double d : differences(curve)) result += d;
        return result;
    });
}
