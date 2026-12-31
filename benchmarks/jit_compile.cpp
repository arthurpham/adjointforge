#include <adjointforge/acceleration.hpp>
#include <adjointforge/hvp.hpp>
#include <adjointforge/jvp.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
namespace af = adjointforge;
using Data = std::vector<double>;
using Index = std::size_t;
using Clock = std::chrono::steady_clock;
constexpr Index rows = 9, inputs = 3;

enum class Model { arithmetic, mixed, repeated };

af::Function model(Index steps, Model kind) {
    af::Recorder r;
    const auto a = r.input(), b = r.input();
    auto y = r.input();
    for (Index i = 0; i < steps; ++i) {
        y = a*y + b;
        if (kind == Model::mixed && i%4 == 3) y = af::log1p(y);
        if (kind == Model::repeated) {
            // Same recurrence as Arithmetic on these inputs. Both
            // operands alias, but only the subtraction cancels.
            const auto twice = y+y;
            const auto zero = twice-twice;
            y = twice*0.5 + zero;
        }
    }
    return r.finalize(y);
}

struct Cases {
    Data x, d, values, tangents, gradients, products;

    Cases(Index steps, bool mixed)
        : x(rows*inputs), d(x.size()), values(rows), tangents(rows), gradients(x.size()), products(x.size()) {
        for (Index i = 0; i < rows; ++i) {
            const Index k = i*inputs;
            const double a = x[k] = 0.992 + 0.0001*static_cast<double>(i);
            const double b = x[k+1] = 0.0007;
            double y = x[k+2] = 0.075;
            const double da = d[k] = 0.01, db = d[k+1] = -0.0003;
            double dy = d[k+2] = 0.002;
            // Directly propagate all three first partials and their changes.
            std::array<double, inputs> g{0,0,1}, h{};
            for (Index j = 0; j < steps; ++j) {
                for (Index m = 0; m < inputs; ++m) {
                    h[m] = a*h[m] + da*g[m] + (m == 0 ? dy : 0.0);
                    g[m] = a*g[m] + (m == 0 ? y : (m == 1 ? 1.0 : 0.0));
                }
                dy = a*dy + da*y + db;
                y = a*y + b;
                if (mixed && j%4 == 3) {
                    const double factor = 1.0 / (1.0+y);
                    dy *= factor;
                    for (Index m = 0; m < inputs; ++m) {
                        h[m] = factor*(h[m] - dy*g[m]);
                        g[m] *= factor;
                    }
                    y = std::log1p(y);
                }
            }
            values[i] = y;
            tangents[i] = dy;
            std::copy(g.begin(), g.end(), gradients.begin()+k);
            std::copy(h.begin(), h.end(), products.begin()+k);
        }
    }
};

void compare(const Data& actual, const Data& expected) {
    for (Index i = 0; i < expected.size(); ++i)
        if (!(std::abs(actual[i] - expected[i]) <= 1e-10*(1.0 + std::abs(expected[i]))))
            throw std::runtime_error("JIT compilation benchmark failed numerical validation");
}

template<class Plan>
void validate(const Plan& plan, const Cases& cases) {
    auto w = plan.createWorkspace();
    Data values(rows), gradient(rows*inputs);
    if constexpr (std::is_same_v<Plan, af::JvpAccelerator>) {
        Data tangents(rows);
        plan.evaluate(w, cases.x, cases.d, rows, values, tangents);
        compare(tangents, cases.tangents);
    } else {
        if constexpr (std::is_same_v<Plan, af::HvpAccelerator>) {
            Data products(rows*inputs);
            plan.evaluate(w, cases.x, cases.d, rows, values, gradient, products);
            compare(products, cases.products);
        } else {
            plan.evaluate(w, cases.x, rows, values, &gradient);
        }
        compare(gradient, cases.gradients);
    }
    compare(values, cases.values);
}

template<class Plan>
void measure(const af::Function& f, af::Backend backend, const char* name, const char* sweep,
             const Cases& cases, Index samples) {
    std::cout << name << ' ' << af::backendName(backend) << ' ' << sweep;
    Index bytes = 0;
    {
        const Plan warm(f, backend, af::Compilation::jit);
        validate(warm, cases);
        if (!warm.compiled()) {
#ifdef AF_EXPECT_JIT
            throw std::runtime_error("Expected native compilation");
#else
            std::cout << " skipped (native code unavailable)\n";
            return;
#endif
        }
        bytes = warm.codeBytes();
    }

    Data us(samples);
    for (Index i = 0; i < samples; ++i) {
        const auto start = Clock::now();
        const Plan plan(f, backend, af::Compilation::jit);
        const auto stop = Clock::now();
        us[i] = std::chrono::duration<double, std::micro>(stop-start).count();
        if (!bytes || plan.codeBytes() != bytes || plan.backend() != backend)
            throw std::runtime_error("Inconsistent native compilation");
        if (i + 1 == samples) validate(plan, cases);
    }
    std::sort(us.begin(), us.end());
    const auto median = us[samples/2];
    std::cout << ' ' << f.nodeCount() << ' ' << bytes << ' ' << std::fixed << std::setprecision(2)
              << median << ' ' << 1000.0*median/static_cast<double>(f.nodeCount()) << '\n';
}

struct Plans {
    af::HvpAccelerator hvp;
    af::Accelerator reverse;
    af::JvpAccelerator forward;

    Plans(const af::Function& f, af::Backend backend, bool shared)
        : hvp(f, backend, af::Compilation::jit),
          reverse(shared ? hvp.firstOrder() : af::Accelerator(f, backend, af::Compilation::jit)),
          forward(shared ? hvp.jvp() : af::JvpAccelerator(f, backend, af::Compilation::jit)) {}

    void check(const Cases& cases) const {
        validate(hvp, cases);
        validate(reverse, cases);
        validate(forward, cases);
    }

    Index bytes(bool shared) const {
        if (!hvp.compiled() || !reverse.compiled() || !forward.compiled()) return 0;
        return hvp.codeBytes() + (shared ? 0 : reverse.codeBytes() + forward.codeBytes());
    }
};

void group(const af::Function& f, af::Backend backend, bool mixed, const Cases& cases, Index samples) {
    std::array<Index, 2> bytes{};
    std::array<Data, 2> us{Data(samples), Data(samples)};
    std::cout << (mixed ? "Mixed" : "Arithmetic") << ' ' << af::backendName(backend);
    for (bool shared : {false, true}) {
        const Plans warm(f, backend, shared);
        warm.check(cases);
        bytes[shared] = warm.bytes(shared);
        if (!bytes[shared]) {
#ifdef AF_EXPECT_JIT
            throw std::runtime_error("Expected shared native compilation");
#else
            std::cout << " skipped (native code unavailable)\n";
            return;
#endif
        }
    }
    for (Index i = 0; i < samples; ++i) {
        for (Index j = 0; j < 2; ++j) {
            const bool shared = (i+j)%2 != 0;
            const auto start = Clock::now();
            const Plans plans(f, backend, shared);
            const auto stop = Clock::now();
            us[shared][i] = std::chrono::duration<double, std::micro>(stop-start).count();
            if (plans.bytes(shared) != bytes[shared])
                throw std::runtime_error("Shared plan size mismatch");
            if (i + 1 == samples) plans.check(cases);
        }
    }
    if (bytes[1] >= bytes[0]) throw std::runtime_error("Native code was not shared");
    for (auto& times : us) std::sort(times.begin(), times.end());
    std::cout << ' ' << bytes[0] << ' ' << bytes[1] << ' ' << std::fixed << std::setprecision(2)
              << us[0][samples/2] << ' ' << us[1][samples/2] << '\n';
}

void budget(Index samples) {
    constexpr auto target = af::Backend::sse2;
    constexpr auto jit = af::Compilation::jit;
    if (!af::isAvailable(target)) return;
    if (!af::HvpAccelerator(model(8, Model::arithmetic), target, jit).compiled()) return;
    // At the same length one graph exceeds the code limit and the other
    // fits. Validate both execution paths with a full group and a tail.
    constexpr Index count = 180001;
    std::cout << "SSE2 HVP budget, nodes " << count
              << "\nOperation CodeBytes MedianUs\n";
    for (bool product : {true,false}) {
        af::Recorder r;
        r.reserveNodes(count);
        const auto x = r.input();
        auto y = x;
        for (Index i = 1; i < count; ++i) y = product ? y*x : y-y;
        const auto f = r.finalize(y);
        Index bytes = 0;
        Data times(samples);
        for (Index i = 0; i < samples; ++i) {
            const auto start = Clock::now();
            const af::HvpAccelerator plan(f, target, jit);
            const auto stop = Clock::now();
            times[i] = std::chrono::duration<double, std::micro>(stop-start).count();
            if (product && plan.compiled()) throw std::runtime_error("Exceeded native code budget");
#ifdef AF_EXPECT_JIT
            if (!product && !plan.compiled()) throw std::runtime_error("Premature JIT fallback");
#endif
            if (i && plan.codeBytes() != bytes) throw std::runtime_error("Inconsistent budget decision");
            bytes = plan.codeBytes();
            if (i + 1 == samples) {
                auto w = plan.createWorkspace();
                Data ones(3,1), values(3), gradient(3), h(3);
                plan.evaluate(w, ones, ones, 3, values, gradient, h);
                const double n = product ? static_cast<double>(count) : 0;
                if (values != Data(3, product ? 1 : 0) || gradient != Data(3,n) || h != Data(3,n*(n-1)))
                    throw std::runtime_error("Large graph HVP mismatch");
            }
        }
        std::sort(times.begin(), times.end());
        std::cout << (product ? "Product " : "Difference ") << bytes << ' ' << times[samples/2] << '\n';
    }
}

void construction(Index steps, Index samples,
                  std::initializer_list<Model> models = {Model::arithmetic, Model::mixed}) {
    std::cout << "JIT construction, steps " << steps << ", samples " << samples
              << "\nModel Backend Sweep Nodes CodeBytes MedianUs NsPerNode\n";
    for (auto kind : models) {
        const auto f = model(steps, kind);
        const Cases cases(steps, kind == Model::mixed);
        const auto name = kind == Model::repeated ? "Repeated" :
                          kind == Model::mixed ? "Mixed" : "Arithmetic";
        for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
            if (!af::isAvailable(target)) continue;
            measure<af::Accelerator>(f, target, name, "Gradient", cases, samples);
            measure<af::JvpAccelerator>(f, target, name, "JVP", cases, samples);
            measure<af::HvpAccelerator>(f, target, name, "HVP", cases, samples);
        }
    }
}

void run(bool smoke) {
    const Index steps = smoke ? 129 : 8192, samples = smoke ? 1 : 7;
    construction(steps, samples);
    std::cout << "Shared JIT preparation, steps " << steps << ", samples " << samples
              << "\nModel Backend SeparateBytes SharedBytes SeparateUs SharedUs\n";
    for (bool mixed : {false, true}) {
        const auto f = model(steps, mixed ? Model::mixed : Model::arithmetic);
        const Cases cases(steps, mixed);
        for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512})
            if (af::isAvailable(target)) group(f, target, mixed, cases, samples);
    }
    budget(samples);
}
} // namespace

int main(int argc, char** argv) {
    const bool sizes = argc > 1 && std::string_view(argv[1]) == "--sizes";
    const bool repeated = argc > 1 && std::string_view(argv[1]) == "--repeated";
    const int next = sizes || repeated ? 2 : 1;
    const bool smoke = argc == next + 1 && std::string_view(argv[next]) == "--smoke";
    if (argc != next && !smoke) {
        std::cerr << "Usage: adjointforge_jit_compile_benchmark [--sizes|--repeated] [--smoke]\n";
        return 2;
    }
    if (sizes) {
        // Direct, compact adjoints and two compact maps on AVX targets.
        for (Index steps : {96u, 512u, 2049u}) construction(steps, smoke ? 1 : 7);
    } else if (repeated) {
        for (Index steps : {31u, 257u, 2049u}) construction(steps, smoke ? 1 : 7, {Model::repeated});
    } else run(smoke);
}
