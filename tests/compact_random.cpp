#include <adjointforge/compact.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/serialization.hpp>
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
using Index = std::size_t;
using Buffer = std::vector<double>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void compare(double actual, double expected, Index row, Index k, const char* mode) {
    if (actual == expected && std::signbit(actual) == std::signbit(expected)) return;
    std::cerr << std::setprecision(17) << mode << " row=" << row << " output=" << k
              << " expected " << expected << ", got " << actual << '\n';
    throw std::runtime_error("Incorrect compact replay");
}

void exercise(const af::Function& f, const Buffer& inputs, Index rows, Index exactSlots = 0) {
    const af::ValuePlan p(f);
    const auto n = f.inputCount(), m = f.outputCount();
    const auto slots = p.workspaceBytes()/sizeof(double);
    const auto bytes = slots <= 256 ? 1u : slots <= 65536 ? 2u : 4u;
    if (!slots || slots < n || slots > f.nodeCount() || p.workspaceBytes() != slots*sizeof(double)
        || (exactSlots && slots != exactSlots) || p.mappingBytes() != bytes*f.nodeCount()) {
        std::cerr << "inputs=" << n << " nodes=" << f.nodeCount() << " slots=" << slots
                  << " mapping bytes=" << p.mappingBytes() << '\n';
        throw std::runtime_error("Incorrect compact storage size");
    }

    auto ref = f.createWorkspace();
    auto w = p.createWorkspace();
    Buffer batch(rows*m, missing), one(n), result(m);
    p.evaluateBatch(w, inputs, rows, batch);
    auto j = p.createJvpWorkspace();
    Buffer directions(rows*n), step(n), expected(m), values(rows*m, missing), changes(rows*m, missing);
    for (Index i = 0; i < directions.size(); ++i)
        directions[i] = static_cast<double>(i%11)/8.0 - 0.5;
    p.evaluateBatchJvp(j, inputs, directions, rows, values, changes);
    // Reverse the row order to expose stale values from the previous call.
    for (Index row = rows; row-- > 0;) {
        for (Index j = 0; j < n; ++j) one[j] = inputs[row*n+j];
        ref.setInputs(one);
        f.forward(ref);
        for (Index k = 0; k < n; ++k) step[k] = directions[row*n+k];
        f.jvp(ref, step, expected);
        std::fill(result.begin(), result.end(), missing);
        p.evaluate(w, one, result);
        for (Index k = 0; k < m; ++k) {
            compare(result[k], ref.value(k), row, k, "single");
            compare(batch[row*m+k], ref.value(k), row, k, "batch");
            compare(values[row*m+k], ref.value(k), row, k, "JVP value");
            compare(changes[row*m+k], expected[k], row, k, "JVP tangent");
        }
    }
}

void boundary(Index n) {
    af::Recorder r;
    std::vector<af::Scalar> inputs;
    inputs.reserve(n+1);
    Buffer data(2*n);
    for (Index i = 0; i < n; ++i) {
        inputs.push_back(r.input());
        data[i] = static_cast<double>(i);
        data[n+i] = -static_cast<double>(n-i);
    }
    data[0] = -0.0;
    exercise(r.finalize(inputs), data, 2, n);
    // With every input pinned, computing a new output must grow the map
    // even when a wider index is required only for this final result.
    inputs.push_back(af::fma(inputs.back(), inputs[n-2], inputs.front()));
    exercise(r.finalize(inputs), data, 2, n+1);
}

void lifetimes() {
    // Pin arbitrary subsets of the operands. Cover every last-use mask
    // including the case where all three slots survive the operation.
    for (unsigned mask = 0; mask < 8; ++mask) {
        af::Recorder r;
        const std::vector<af::Scalar> args{r.input(), r.input(), r.input()};
        const auto z = af::fma(args[0], args[1], args[2]);
        std::vector<af::Scalar> out{z,z};
        for (Index i = 0; i < args.size(); ++i) {
            if (mask & (1u << i)) continue;
            out.push_back(args[i]);
            out.push_back(args[i]);
        }
        exercise(r.finalize(out), {3,5,7, -0.0,1,-1}, 2, mask ? 3 : 4);
    }

    af::Recorder r;
    const auto x = r.input();
    (void)r.input();
    const auto y = r.input();
    const auto a = af::fma(y,x,y);
    const auto b = af::fma(a,a,a);
    // The unused input slot can hold a constant. Releasing repeated
    // operands twice would allow that constant to overwrite a live value.
    const auto c = r.constant(4);
    const auto d = af::fma(x,c,b);
    exercise(r.finalize({d,c,x,d}), {2,8,1, -3,5,4}, 2, 3);

    // All non-inputs are outputs. Duplicate output IDs do not affect
    // peak liveness, even where an extra slot would widen the map.
    for (Index count : {256u, 257u, 65536u, 65537u}) {
        af::Recorder constants;
        std::vector<af::Scalar> outputs;
        for (Index i = 0; i < count; ++i)
            outputs.push_back(constants.constant(static_cast<double>(i)));
        outputs.push_back(outputs.front());
        exercise(constants.finalize(outputs), {}, 1, count);
    }
}

void deep() {
    // The slot width depends on the number of simultaneous values.
    af::Recorder r;
    const auto x = r.input(), early = -x;
    auto p = early;
    for (unsigned i = 0; i < 65537; ++i) p = -p;
    const auto f = r.finalize({p, early, x, early});
    if (af::ValuePlan(f).workspaceBytes() > 4*sizeof(double))
        throw std::runtime_error("A unary chain did not recycle slots");
    exercise(f, {-0.0, 0.0, -3.25, 4.5}, 4);
}

af::Function model(unsigned seed) {
    std::minstd_rand rng(seed);
    af::Recorder r;
    const auto x = r.input(), early = af::fma(x, x, x)*0.5;
    const auto negZero = r.constant(-0.0);
    std::vector<af::Scalar> pool{x, early};
    // Interleaved declarations include unused inputs, all live at entry.
    const Index widths[] = {1, 3, 8, 17, 61, 269};
    for (Index j = 1; j < widths[seed%6]; ++j) {
        const auto a = r.input();
        if (j%7) pool.push_back(j%3 ? a : a*a);
    }
    auto p = early;
    const unsigned steps = 44 + (37*seed)%97;
    for (unsigned i = 0; i < steps; ++i) {
        const auto a = pool[rng()%pool.size()], b = pool[rng()%pool.size()];
        const auto t = (p+a)*0.25;
        switch (rng()%13) {
        case 0: p = af::fma(t, t, t); break;
        case 1: p = af::fma(t, b, t); break;
        case 2: p = af::select(a > b, t, -t); break;
        case 3: p = af::select(t <= a, t, t); break;
        case 4: p = af::sin(t) / (1.0+b*b); break;
        case 5: p = (af::max)(t, (af::min)(a, b)); break;
        case 6: p = af::pow(0.5+t*t, 1.0+0.25*b); break;
        case 7: p = af::log1p(t*t); break;
        case 8: p = af::hypot(t,b)*0.5; break;
        case 9: p = (t+t)*0.5 - (b-b); break;
        case 10: p = af::normal_cdf(t); break;
        case 11: p = af::sqrt(0.5+t*t); break;
        default: p = af::atan2(t, 1.0+b*b); break;
        }
        pool.push_back(p);
    }
    // Duplicate and out-of-order outputs must survive long after their last
    // use in arithmetic. Optimization can also merge the two FMA expressions.
    std::vector<af::Scalar> outputs{p, early, negZero, x, p, af::fma(x,x,x)*0.5};
    for (unsigned k = 0; k < seed%17; ++k) outputs.push_back(pool[rng()%pool.size()]);
    return r.finalize(outputs);
}
} // namespace

int main() {
    lifetimes();
    for (Index n : {255u, 256u, 257u, 65535u, 65536u, 65537u}) boundary(n);
    deep();
    constexpr Index rows = 13;
    for (unsigned seed = 1; seed <= 36; ++seed) {
        try {
            const auto f = model(seed);
            std::minstd_rand rng(193 + seed);
            Buffer inputs(rows*f.inputCount());
            for (auto& x : inputs) x = static_cast<double>(rng()%513)/512.0 - 0.5;
            inputs[0] = -0.0;
            exercise(f, inputs, rows);
            exercise(af::optimize(f), inputs, rows);
            exercise(af::deserialize(af::serialize(f)), inputs, rows);
        } catch (...) {
            std::cerr << "Compact graph seed " << seed << '\n';
            throw;
        }
    }
}
