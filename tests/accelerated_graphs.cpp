#include <adjointforge/acceleration.hpp>
#include <adjointforge/optimize.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;

namespace {
using Buffer = std::vector<double>;
using Backend = af::Backend;
constexpr std::size_t rows = 37; // Full blocks and a tail for every width.

af::Predicate condition(unsigned seed, af::Scalar x, af::Scalar y) {
    switch (seed % 6) {
    case 0: return x < y;
    case 1: return x <= y;
    case 2: return x > y;
    case 3: return x >= y;
    case 4: return x == y;
    default: return x != y;
    }
}

af::Function model(unsigned seed) {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto z = r.input();
    auto t = r.input();
    auto flag = condition(seed, x, y);
    auto lo = (af::min)(x, y);
    auto hi = (af::max)(y, x);
    std::vector<af::Scalar> nodes{x, y, z, t, lo, hi, x * z + y * t};
    std::minstd_rand rng(seed);
    // Exercise both direct indexing and larger mixed reverse schedules.
    const unsigned steps = (seed % 4 == 0 ? 72 : 8) + seed % 17;
    for (unsigned i = 0; i < steps; ++i) {
        const auto a = nodes.back();
        const auto b = nodes[rng() % nodes.size()];
        auto u = (a + b) * 0.25 - t * z;
        switch (rng() % 9) {
        case 0: u = af::sin(u) + af::log1p(b * b); break;
        case 1: u = af::sqrt(1.0 + u * u) / (1.0 + b * b); break;
        case 2: u = af::fma(u, z, u); break;
        case 3: u = af::select(flag, u, -b); break;
        case 4: u = af::atan2(u, 1.0 + t * t); break;
        case 5: u = af::hypot(u, b) * 0.5; break;
        case 6: u = af::pow(1.0 + u * u, 0.25 * z); break;
        case 7: u = af::select(u > 0.0, u, u * u * 0.25); break;
        default: u = u + u - b * 0.25; break;
        }
        nodes.push_back(u);
    }
    auto v = nodes.back();
    auto payoff = af::select(flag, v + lo, hi - v);
    return r.finalize({payoff, v * v + v, lo - hi, af::select(flag, 1.0, 0.0),
                       nodes[8] * x + z * t, payoff});
}

Buffer scenarios(unsigned seed) {
    std::minstd_rand rng(seed + 500);
    auto draw = [&] { return static_cast<double>(rng() % 513) / 512.0 - 0.5; };
    Buffer inputs;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto x = draw();
        const double offset = row % 3 == 0 ? 0.0 : (row % 3 == 1 ? 0.125 : -0.125);
        inputs.insert(inputs.end(), {x, x + offset, draw(), draw()});
    }
    return inputs;
}

void compare(const Buffer& actual, const Buffer& expected, const char* quantity, std::size_t output) {
    const auto columns = expected.size() / rows;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::abs(actual.at(i) - expected[i]) <= 1e-11 * (1.0 + std::abs(expected[i]))) continue;
        std::cerr << std::setprecision(17) << quantity << " row=" << i / columns
                  << " column=" << i % columns << " reverse output=" << output
                  << " actual=" << actual[i] << " expected=" << expected[i] << '\n';
        throw std::runtime_error("Accelerated replay disagrees with scalar batch");
    }
}

void replay(const af::Function& f, const Buffer& inputs, Backend target, af::Compilation mode) {
    const af::Accelerator accelerator(f, target, mode);
    if (accelerator.backend() != target) throw std::runtime_error("Unexpected backend");
    auto workspace = accelerator.createWorkspace();
    auto ordinary = f.createWorkspace();
    Buffer actual(rows * f.outputCount()), expected(actual.size());
    Buffer gradient(inputs.size()), reference(inputs.size());
    const double missing = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t pass = 0; pass <= f.outputCount(); ++pass) {
        const auto output = pass ? pass - 1 : 0;
        std::fill(actual.begin(), actual.end(), missing);
        std::fill(gradient.begin(), gradient.end(), missing);
        af::evaluateBatch(f, ordinary, inputs, rows, expected, pass ? &reference : nullptr, output);
        accelerator.evaluate(workspace, inputs, rows, actual, pass ? &gradient : nullptr, output);
        compare(actual, expected, pass ? "value" : "value only", output);
        if (pass) compare(gradient, reference, "gradient", output);
    }
    Buffer seeds(actual.size());
    for (std::size_t k = 0; k < seeds.size(); ++k)
        seeds[k] = static_cast<double>(k%13)/8.0 - 0.75;
    af::evaluateBatchVjp(f, ordinary, inputs, rows, expected, seeds, reference);
    accelerator.evaluateVjp(workspace, inputs, rows, actual, seeds, gradient);
    compare(actual, expected, "weighted values", 0);
    compare(gradient, reference, "weighted derivatives", 0);
}
} // namespace

int main() {
    for (unsigned seed = 1; seed <= 36; ++seed) {
        const auto original = model(seed);
        const auto optimized = af::optimize(original);
        const auto inputs = scenarios(seed);
        for (auto target : {Backend::scalar, Backend::sse2, Backend::avx2, Backend::avx512}) {
            if (!af::isAvailable(target)) continue;
            for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
                for (bool compact : {false, true}) {
                    try {
                        replay(compact ? optimized : original, inputs, target, mode);
                    } catch (const std::exception& e) {
                        std::cerr << "seed=" << seed << " optimized=" << compact
                                  << " backend=" << af::backendName(target)
                                  << " jit=" << (mode == af::Compilation::jit) << ' '
                                  << e.what() << '\n';
                        return 1;
                    }
                }
            }
        }
    }
}
