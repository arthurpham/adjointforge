#include <adjointforge/acceleration.hpp>
#include <adjointforge/optimize.hpp>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
constexpr std::size_t cols = 20, rows = 25;
using Buffer = std::vector<double>;

af::Function model(unsigned seed) {
    std::minstd_rand gen(seed);
    af::Recorder r;
    std::vector<af::Scalar> slots;
    for (std::size_t j = 0; j < cols; ++j) slots.push_back(r.input());
    auto p = slots[0];
    const auto steps = 31 + seed % 93;
    for (unsigned i = 0; i < steps; ++i) {
        // Mix recent and distant values with independently updated adjoints.
        // Leave the last input free to control the exponential range guard.
        const auto index = gen() % slots.size();
        auto x = slots[index == cols - 1 ? 0 : index];
        auto y = slots[gen() % (cols - 1)];
        switch (gen() % 14) {
        case 0: p = -p + x * 0.25; break;
        case 1: p = (x - p) * y; break;
        case 2: p = p / 1.125; break;
        case 3: p = af::sqrt(x * x + 2.0) - p * 0.5; break;
        case 4: p = p * 0.75 + af::log(x * x + 1.0); break;
        case 5: p = p * 0.25 + af::exp(y); break;
        case 6: p = p * y + x * x * 0.25; break;
        case 7: p = af::select(x > y, p, -x); break;
        case 8: p = 0.25 * (p + p) - x; break;
        case 9: p = p / (1.0 + x * x); break;
        case 10: p = af::sin(p); break;
        case 11: p = af::log1p(x*x) - p * 0.125; break;
        case 12: p = af::tan(y * 0.25) + p * 0.5; break;
        default: p = af::fma(x, y, p); break;
        }
        slots.push_back(p);
    }
    const auto tail = 1e300 * af::exp(-800.0 + slots[cols - 1]);
    return r.finalize({p, p + slots[cols] * slots[cols + 1], p * p, p - p, tail});
}

// Stress both operand orders, repeated parents and shared outputs
// across compact regions. Each sine breaks a forward span.
af::Function adjacent() {
    af::Recorder r;
    std::vector<af::Scalar> x;
    for (std::size_t k = 0; k < cols; ++k) x.push_back(r.input());
    auto p = x.front();
    std::vector<af::Scalar> outputs;
    for (std::size_t k = 0; k < 1100; ++k) {
        auto y = x[k % (cols-1)];
        p = y - p;
        p = p * x[(k+3) % (cols-1)];
        p = y * p;
        p = p + x[(k+7) % (cols-1)];
        if (k % 59 == 0) p = af::sin(p+p);
        if (k % 101 == 0) outputs.push_back(p);
    }
    outputs.push_back(p);
    outputs.push_back(af::exp(x.back()-800.0) + p);
    return r.finalizeAndReset(outputs);
}

bool check(const af::Function& f, af::Backend b, Buffer input) {
    const af::Accelerator interp(f, b), jit(f, b, af::Compilation::jit);
    if (!jit.compiled()) return false;
    auto a = interp.createWorkspace(), c = jit.createWorkspace();
    Buffer v(rows * f.outputCount()), d(rows * cols), v2(v.size()), d2(d.size());
    for (int pass = 0; pass < 2; ++pass) {
        // Switch from scaled interpreter pullbacks to native reverse regions.
        if (pass) for (std::size_t i = 0; i < rows; ++i) input[i * cols + cols - 1] += 110.0;
        for (std::size_t k = 0; k < f.outputCount(); ++k) {
            interp.evaluate(a, input, rows, v, &d, k);
            jit.evaluate(c, input, rows, v2, &d2, k);
            if (v != v2 || d != d2) {
                std::cerr << af::backendName(b) << " pass " << pass << " output " << k << '\n';
                throw std::runtime_error("Register reuse changed a result");
            }
        }
    }
    return true;
}
} // namespace

int main() {
    std::minstd_rand rng(994);
    bool ran = false;
    for (unsigned seed = 1; seed <= 64; ++seed) {
        const auto f = model(seed);
        const auto reduced = af::optimize(f);
        Buffer inputs(rows * cols);
        for (auto& x : inputs) x = static_cast<double>(rng() % 513) / 512.0 - 0.5;
        for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
            if (!af::isAvailable(target)) continue;
            try {
                if (seed == 1 && !check(adjacent(), target, inputs)) return 77;
                if (!check(f, target, inputs) || !check(reduced, target, inputs)) return 77;
                ran = true;
            } catch (...) {
                std::cerr << "Graph seed " << seed << '\n';
                throw;
            }
        }
    }
    return ran ? 0 : 77;
}
