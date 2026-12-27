#include <adjointforge/adjointforge.hpp>
#include <adjointforge/optimize.hpp>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
// Independent forward-mode reference, seeded along one input at a time.
struct Dual {
    double v, d;
    Dual(double value, double tangent = 0.0) : v(value), d(tangent) {}
};

Dual operator+(Dual a, Dual b) { return {a.v + b.v, a.d + b.d}; }
Dual operator-(Dual a, Dual b) { return {a.v - b.v, a.d - b.d}; }
Dual operator*(Dual a, Dual b) { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
Dual operator/(Dual a, Dual b) {
    return {a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v)};
}
Dual sin(Dual a) { return {std::sin(a.v), std::cos(a.v) * a.d}; }
Dual log1p(Dual a) { return {std::log1p(a.v), a.d / (1 + a.v)}; }
Dual atan(Dual a) { return {std::atan(a.v), a.d / (1 + a.v * a.v)}; }
Dual hypot(Dual a, Dual b) {
    const double r = std::sqrt(a.v * a.v + b.v * b.v);
    return {r, (a.v * a.d + b.v * b.d) / r};
}
Dual fma(Dual a, Dual b, Dual c) {
    return {std::fma(a.v, b.v, c.v), a.d * b.v + a.v * b.d + c.d};
}

template<class T>
std::vector<T> graph(unsigned seed, T a, T b, T c) {
    std::minstd_rand random(seed);
    std::vector<T> nodes{a, b, c, a + 0.25 * b - c};
    for (int step = 0; step < 24; ++step) {
        const auto& x = nodes.back();
        const auto& y = nodes[random() % nodes.size()];
        // Keep the chain bounded, reuse older nodes and avoid singularities.
        switch (random() % 7) {
        case 0: nodes.push_back(sin(x + y)); break;
        case 1: nodes.push_back(atan(x - y)); break;
        case 2: nodes.push_back(x / (1.0 + y * y)); break;
        case 3: nodes.push_back(log1p(x * x) - 0.25 * y); break;
        case 4: nodes.push_back(0.5 * hypot(x, 1.0 + y * y) / (1.0 + y * y)); break;
        case 5: nodes.push_back(fma(0.25, y, 0.5 * x)); break;
        case 6: nodes.push_back(0.5 * (x + y)); break;
        }
    }
    return {nodes.back(), nodes[12], nodes[12] * nodes.back() + nodes[3]};
}

void check(double actual, double expected, const char* quantity, std::size_t index) {
    if (!(std::abs(actual - expected) <= 1e-11 * (1.0 + std::abs(expected)))) {
        std::cerr << std::setprecision(17) << quantity << '[' << index << "] expected "
                  << expected << ", got " << actual << '\n';
        throw std::runtime_error("Numerical mismatch");
    }
}

void run(unsigned seed, int& scenario) {
    adjointforge::Recorder recorder;
    auto a = recorder.input();
    auto b = recorder.input();
    auto c = recorder.input();
    const auto f = recorder.finalize(graph(seed, a, b, c));
    const auto fast = adjointforge::optimize(f);
    auto w = f.createWorkspace();
    auto optimized = fast.createWorkspace();
    // Raw engine draws give the same cases across standard libraries.
    std::minstd_rand random(seed + 1000);
    auto draw = [&] { return static_cast<double>(random() % 2049) / 1024.0 - 1.0; };
    for (scenario = 0; scenario < 4; ++scenario) {
        const std::array<double, 3> input{draw(), draw(), draw()};
        const std::array<double, 3> weights{draw(), draw(), draw()};
        w.setInputs(input.data(), input.size());
        f.forward(w);
        const std::vector<double> direction{0.25, -0.5, 1.5};
        std::vector<double> changes(f.outputCount());
        f.jvp(w, direction, changes);
        f.reverse(w, weights.data(), weights.size());
        optimized.setInputs(input.data(), input.size());
        fast.forward(optimized);
        fast.reverse(optimized, weights.data(), weights.size());
        const auto predicted = graph(seed, Dual(input[0], direction[0]),
                                     Dual(input[1], direction[1]), Dual(input[2], direction[2]));
        for (std::size_t j = 0; j < weights.size(); ++j)
            check(changes[j], predicted[j].d, "directional derivative", j);
        for (std::size_t i = 0; i < input.size(); ++i) {
            const auto result = graph(seed, Dual(input[0], i == 0), Dual(input[1], i == 1),
                                      Dual(input[2], i == 2));
            double derivative = 0;
            for (std::size_t j = 0; j < weights.size(); ++j) {
                if (i == 0) {
                    check(w.value(j), result[j].v, "output", j);
                    check(optimized.value(j), result[j].v, "optimized output", j);
                }
                derivative += weights[j] * result[j].d;
            }
            check(w.gradient(i), derivative, "weighted gradient", i);
            check(optimized.gradient(i), derivative, "optimized weighted gradient", i);
        }
    }
}
} // namespace

int main() {
    for (unsigned seed = 1; seed <= 128; ++seed) {
        int scenario = -1;
        try {
            run(seed, scenario);
        } catch (const std::exception& error) {
            std::cerr << "Graph seed " << seed << ", scenario " << scenario
                      << " failed: " << error.what() << '\n';
            return 1;
        }
    }
}
