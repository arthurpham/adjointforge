#include <adjointforge/parallel.hpp>
#include <adjointforge/batch.hpp>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {
namespace af = adjointforge;
using Clock = std::chrono::steady_clock;
constexpr std::size_t steps = 12, columns = 3 + steps, chunk = 4096;
constexpr double spot = 100.0, strike = 100.0, vol = 0.20, rate = 0.03;
constexpr double expiry = 1.0, dt = expiry / steps;
constexpr unsigned seed = 73421;

af::Function asianCall() {
    af::Recorder r;
    auto stock = r.input();
    const auto sigma = r.input();
    const auto riskFree = r.input();
    const auto drift = (riskFree - 0.5 * sigma * sigma) * dt;
    const auto diffusion = sigma * std::sqrt(dt);
    af::Scalar sum = 0.0;
    for (std::size_t i = 0; i < steps; ++i) {
        stock *= exp(drift + diffusion * r.input());
        sum += stock;
    }
    const auto payoff = sum / static_cast<double>(steps) - strike;
    return r.finalize(exp(-riskFree * expiry) * af::select(payoff > 0.0, payoff, 0.0));
}

void draw(std::mt19937& rng, double* x) {
    // Explicit Box-Muller transform keeps the draw order independent of the STL.
    static_assert(steps % 2 == 0);
    auto uniform = [&] { return (static_cast<double>(rng()) + 0.5) / 4294967296.0; };
    x[0] = spot;
    x[1] = vol;
    x[2] = rate;
    for (std::size_t i = 3; i < columns; i += 2) {
        const double radius = std::sqrt(-2.0 * std::log(uniform()));
        const double angle = 6.2831853071795864769 * uniform();
        x[i] = radius * std::cos(angle);
        x[i + 1] = radius * std::sin(angle);
    }
}

struct Moments {
    double mean = 0, m2 = 0;

    void add(double sample, double count) {
        const double delta = sample - mean;
        mean += delta / count;
        m2 += delta * (sample - mean);
    }
    double standardError(double count) const { return std::sqrt(m2 / (count - 1) / count); }
};

void validate(const double* x, double price, const double* gradient, std::size_t path) {
    // Direct GBM levels at fixing dates, independent of the recorded recurrence.
    std::array<double, steps> stock{};
    double brownian = 0, average = 0, dVol = 0, dRate = 0;
    for (std::size_t i = 0; i < steps; ++i) {
        const double time = static_cast<double>(i + 1) * dt;
        brownian += std::sqrt(dt) * x[3 + i];
        stock[i] = spot * std::exp((rate - 0.5 * vol * vol) * time + vol * brownian);
        average += stock[i] / steps;
        dVol += stock[i] * (brownian - vol * time) / steps;
        dRate += stock[i] * time / steps;
    }
    auto check = [path](double actual, double expected, const char* field) {
        if (!(std::abs(actual - expected) <= 1e-10 * (1.0 + std::abs(expected))))
            throw std::runtime_error(std::string(field) + " mismatch on path " + std::to_string(path));
    };
    const double factor = average > strike ? std::exp(-rate * expiry) : 0.0;
    check(price, factor * (average - strike), "Price");
    check(gradient[0], factor * average / spot, "Delta");
    check(gradient[1], factor * dVol, "Vega");
    check(gradient[2], factor * (dRate - expiry * (average - strike)), "Rho");
    double suffix = 0;
    for (std::size_t i = steps; i-- > 0;) {
        suffix += stock[i];
        check(gradient[3 + i], factor * vol * std::sqrt(dt) * suffix / steps, "Shock derivative");
    }
}

template<class Evaluate>
void run(const std::string& label, std::size_t paths, Evaluate evaluate) {
    std::mt19937 rng(seed);
    std::vector<double> inputs(chunk * columns), values(chunk), gradients(chunk * columns);
    std::array<Moments, 4> stats{};
    Clock::duration elapsed{};
    const auto missing = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t first = 0; first < paths;) {
        const auto rows = (std::min)(chunk, paths - first);
        for (std::size_t i = 0; i < rows; ++i) draw(rng, inputs.data() + i * columns);
        const af::BatchView batch{rows, {inputs.data(), rows * columns}, {values.data(), rows}};
        const af::BufferView risk{gradients.data(), rows * columns};
        std::fill_n(values.data(), rows, missing);
        std::fill_n(gradients.data(), risk.size, missing);

        const auto start = Clock::now();
        evaluate(batch, risk);
        elapsed += Clock::now() - start;

        for (std::size_t i = 0; i < rows; ++i) {
            const auto* gradient = gradients.data() + i * columns;
            validate(inputs.data() + i * columns, values[i], gradient, first + i);
            const double n = static_cast<double>(first + i + 1);
            stats[0].add(values[i], n);
            for (std::size_t j = 0; j < 3; ++j) stats[j + 1].add(gradient[j], n);
        }
        first += rows;
    }
    const auto count = static_cast<double>(paths);
    const std::chrono::duration<double, std::nano> ns = elapsed;
    std::cout << std::left << std::setw(24) << label << std::right << std::fixed
              << std::setprecision(2) << std::setw(11) << ns.count() / count << std::setprecision(6);
    for (const auto& stat : stats) std::cout << std::setw(13) << stat.mean;
    std::cout << '\n';
    if (label == "scalar") {
        std::cout << std::left << std::setw(35) << "Monte Carlo standard errors" << std::right;
        for (const auto& stat : stats) std::cout << std::setw(13) << stat.standardError(count);
        std::cout << '\n';
    }
}

void benchmark(std::size_t paths) {
    const auto f = asianCall();
    std::cout << "Arithmetic Asian call, " << paths << " paths, seed " << seed
              << ", " << f.nodeCount() << " nodes, " << sizeof(void*) * 8 << "-bit\n"
              << "Runner                      ns/path        Price        Delta         Vega          Rho\n";
    auto w = f.createWorkspace();
    run("scalar", paths, [&](auto b, auto g) { af::evaluateBatch(f, w, b, g); });
    for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
        const af::Accelerator a(f, af::Backend::automatic, mode);
        if (mode == af::Compilation::jit && !a.compiled()) {
            std::cout << "JIT skipped (no native code generated)\n";
            continue;
        }
        const std::string name = std::string(af::backendName(a.backend())) +
                                 (a.compiled() ? " JIT" : " interpreted");
        auto scratch = a.createWorkspace();
        run(name, paths, [&](auto b, auto g) { a.evaluate(scratch, b, g); });
        af::ParallelEvaluator pool(a, 4);
        run(name + " x4", paths, [&](auto b, auto g) { pool.evaluate(b, g); });
    }
}
} // namespace

int main(int argc, char** argv) {
    std::size_t paths = 250000;
    if (argc == 2 && std::string_view(argv[1]) == "--smoke") {
        paths = chunk + 17;
    } else if (argc != 1) {
        if (argc == 3 && std::string_view(argv[1]) == "--paths") {
            const std::string_view arg(argv[2]);
            const auto end = arg.data() + arg.size();
            const auto parsed = std::from_chars(arg.data(), end, paths);
            if (parsed.ec != std::errc{} || parsed.ptr != end) paths = 0;
        } else {
            paths = 0;
        }
        if (paths < 2) {
            std::cerr << "Usage: adjointforge_monte_carlo_benchmark [--smoke | --paths N] (N >= 2)\n";
            return 2;
        }
    }
    benchmark(paths);
}
