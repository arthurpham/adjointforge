#include <adjointforge/hvp.hpp>
#include <adjointforge/optimize.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Index = std::size_t;
constexpr Index cols = 19, rows = 19; // partial tiles in both dimensions

af::Function model(unsigned seed) {
    std::minstd_rand rng(seed);
    af::Recorder r;
    std::vector<af::Scalar> slots;
    for (Index j = 0; j < cols; ++j) slots.push_back(r.input());
    const auto slope = r.constant(1.5) + r.constant(0.25);
    auto p = (slots[0]*slots[0] - slots[1]) / slope;
    const auto first = p;
    // The accumulator keeps every step live. Reuse distant temporaries in
    // both operand positions so the reverse sweeps repeatedly update them.
    const unsigned steps = 48 + (seed*31) % 73;
    for (unsigned i = 0; i < steps; ++i) {
        const auto x = slots[rng() % cols];
        const auto y = slots[rng() % slots.size()];
        switch (rng() % 8) {
        case 0: p = (p+p)*0.25 + y*x; break;
        case 1: p = (x-p) / -1.875; break;
        case 2: p = -p * 0.5 + y*y*0.25; break;
        case 3: p = (p-y) * x; break;
        case 4: p = x*p + p*x; break;
        case 5: p = 0.25*(p*p + x) - y*0.5; break;
        case 6: p = (p+x) / slope - (x-x); break;
        default: p = 0.125 - (p + y) / 2.25; break;
        }
        // Alternate uninterrupted arithmetic with spans split by operations
        // requiring a different local derivative or a lane-specific choice.
        if (seed % 2 && i % 12 == 5) {
            switch ((i/12) % 4) {
            case 0: p = af::exp(p*0.25) - 1.0; break;
            case 1: p = af::sin(p) / (1.0 + x*x); break;
            case 2: p = af::select(x > slots[0], p*y, p+x); break;
            default: p = af::fma(x, p, p*0.25); break;
            }
        }
        slots.push_back(p);
    }
    const auto mid = slots[cols + steps/2];
    return r.finalize({p*p + first*mid, -p/1.125 + mid*mid, p, slope*slots[2], p-p});
}

struct Result {
    Buffer value, gradient, product;
    explicit Result(Index n) : value(rows, -99.0), gradient(rows*n, -99.0), product(rows*n, -99.0) {}
};

void compare(const Buffer& got, const Buffer& ref, const char* field,
             Index good = rows, bool exact = true) {
    const auto width = ref.size()/rows;
    for (Index i = 0; i < ref.size(); ++i) {
        const double tolerance = exact ? 0.0 : 2e-12*(1.0 + std::abs(ref[i]));
        if (i/width < good ? std::abs(got[i]-ref[i]) <= tolerance : std::isnan(got[i])) continue;
        std::cerr << std::setprecision(17) << field << " row=" << i/width << " col=" << i%width
                  << " got " << got[i] << " expected " << ref[i] << '\n';
        throw std::runtime_error("Incorrect native HVP");
    }
}

void replay(const af::Function& f, af::Backend target, unsigned seed) {
    const af::HvpAccelerator scalar(f, af::Backend::scalar), simd(f, target);
    const af::HvpAccelerator native(f, target, af::Compilation::jit);
    if (!native.compiledHvp() || !native.compiled() || simd.compiledHvp() || scalar.compiledHvp())
        throw std::runtime_error("Unexpected HVP compilation status");
    auto s = scalar.createWorkspace(), v = simd.createWorkspace(), w = native.createWorkspace();
    std::minstd_rand rng(937 + seed);
    Buffer x(rows*cols), d(x.size());
    const auto draw = [&] { return static_cast<double>(rng()%257)/256.0 - 0.5; };
    for (auto& a : x) a = draw();
    for (auto& a : d) a = 2.0*draw();
    for (Index i = 0; i < rows; i += 5) std::fill_n(d.data() + i*cols, cols, 0.0);
    // Reuse every workspace after nonzero curvature, a linear output, a
    // cancellation, all-zero directions and a new point with new directions.
    for (Index pass = 0; pass < f.outputCount()+2; ++pass) {
        if (pass == f.outputCount()) std::fill(d.begin(), d.end(), 0.0);
        if (pass > f.outputCount()) {
            for (auto& a : x) a = draw();
            for (auto& a : d) a = draw();
        }
        const Index k = pass < f.outputCount() ? pass : 0;
        Result ref(cols), packed(cols), jit(cols);
        try {
            scalar.evaluate(s, x, d, rows, ref.value, ref.gradient, ref.product, k);
            simd.evaluate(v, x, d, rows, packed.value, packed.gradient, packed.product, k);
            native.evaluate(w, x, d, rows, jit.value, jit.gradient, jit.product, k);
            compare(jit.value, packed.value, "packed value");
            compare(jit.gradient, packed.gradient, "packed gradient");
            compare(jit.product, packed.product, "packed product");
            compare(jit.value, ref.value, "scalar value", rows, false);
            compare(jit.gradient, ref.gradient, "scalar gradient", rows, false);
            compare(jit.product, ref.product, "scalar product", rows, false);
        } catch (...) {
            std::cerr << af::backendName(target) << " seed=" << seed << " pass=" << pass << '\n';
            throw;
        }
    }
}

void frequentUpdates(af::Backend target) {
    // Exercise both operand positions for a cached destination. Reuse
    // contributions to the same parent with and without intervening
    // register evictions and interpreter boundaries.
    af::Recorder r;
    std::vector<af::Scalar> args;
    for (Index i = 0; i < cols; ++i) args.push_back(r.input());
    const auto x = args[0], y = args[1];
    auto p = x*y;
    for (Index i = 0; i < 128; ++i) {
        const auto z = args[2 + i%(cols-2)];
        const auto mixed = af::fma(x,y,x) - af::fma(y,x,y);
        const auto repeated = af::fma(x,x,x);
        p = (0.25*p + x - x) + (y*z - x*z);
        p = af::fma(p,z,y) + (mixed + repeated) - y;
        if (i%16 == 15) p = af::sin(p);
    }
    const auto f = r.finalize({p, x*p - y, p*p, p-p, x-y});
    replay(f, target, 300);
    replay(af::optimize(f), target, 301);
}

void overflow(af::Backend target) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    // In the first graph the tangent overflows before a zero multiplier.
    // In the second the curvature overflows at x-x but cannot reach an input.
    const auto f = r.finalize({(x/0.125)*0.0, ((x-x)*y)*2.0, x*x + y});
    const af::HvpAccelerator a(f, target, af::Compilation::jit);
    auto w = a.createWorkspace();
    Buffer input(rows*2, 0.25), d(rows*2, 1.0);
    Result ref(2), out(2);
    auto evaluate = [&](Index k, Result& dest) {
        a.evaluate(w, input, d, rows, dest.value, dest.gradient, dest.product, k);
    };
    constexpr Index bad = 9;
    for (Index k = 0; k < 2; ++k) {
        evaluate(k, ref);
        d[bad*2+k] = (std::numeric_limits<double>::max)();
        try {
            evaluate(k, out);
            throw std::runtime_error("Hidden HVP overflow accepted");
        } catch (const std::overflow_error&) {}
        compare(out.value, ref.value, "value prefix", bad);
        compare(out.gradient, ref.gradient, "gradient prefix", bad);
        compare(out.product, ref.product, "product prefix", bad);
        d[bad*2+k] = 1.0;
        evaluate(2, out);
        for (Index i = 0; i < rows; ++i)
            if (out.product[i*2] != 2.0 || out.product[i*2+1] != 0.0)
                throw std::runtime_error("Stale HVP after failure");
    }
}
} // namespace

int main() {
    bool ran = false;
    af::Recorder r;
    const auto x = r.input();
    const auto square = r.finalize(x*x);
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        const af::Accelerator first(square, target, af::Compilation::jit);
        if (!first.compiled()) continue;
        const af::HvpAccelerator probe(square, target, af::Compilation::jit);
        if (!probe.compiled() || !probe.compiledHvp())
            throw std::runtime_error("Missing native square HVP");
        const af::HvpAccelerator reciprocal(r.finalize(1.0/x), target, af::Compilation::jit);
        if (!reciprocal.compiled() || reciprocal.compiledHvp())
            throw std::runtime_error("Expected a native forward sweep only");
        ran = true;
        overflow(target);
        frequentUpdates(target);
        for (unsigned seed = 1; seed <= 12; ++seed) {
            const auto f = model(seed);
            replay(f, target, seed);
            if (seed <= 4) replay(af::optimize(f), target, seed);
        }
    }
    return ran ? 0 : 77;
}
