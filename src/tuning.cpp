#include <adjointforge/tuning.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace adjointforge {
namespace {
using Vector = std::vector<double>;
using Index = std::size_t;
using Clock = std::chrono::steady_clock;

struct Dimensions {
    Index values, gradients, products;
};

struct Results {
    Vector values, gradients, products;
    explicit Results(Dimensions d)
        : values(d.values), gradients(d.gradients), products(d.products) {}

    void reset() {
        for (auto v : {&values, &gradients, &products})
            std::fill(v->begin(), v->end(), std::numeric_limits<double>::quiet_NaN());
    }
    void verify(const Results& reference) const {
        const auto check = [](const Vector& got, const Vector& expected) {
            for (Index i = 0; i < expected.size(); ++i)
                if (!std::isfinite(got[i]) ||
                    !(std::abs(got[i] - expected[i]) <= 1e-12 * (1.0 + std::abs(expected[i]))))
                    throw std::runtime_error("Tuning result disagrees with scalar replay");
        };
        check(values, reference.values);
        check(gradients, reference.gradients);
        check(products, reference.products);
    }
};

Index elements(Index rows, Index columns) {
    constexpr auto capacity = static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)())
                              / sizeof(double);
    if (columns && rows > capacity / columns)
        throw std::length_error("Tuning dimensions exceed addressable storage");
    return rows * columns;
}

void validate(const Function& f, const Vector& inputs, Index rows, Index output) {
    if (!rows) throw std::invalid_argument("Tuning requires at least one row");
    if (output >= f.outputCount()) throw std::out_of_range("Tuning output index");
    if (inputs.size() != elements(rows, f.inputCount()))
        throw std::invalid_argument("Wrong tuning input size");
}

template<class Call>
double measure(Call call, Index& repetitions, Results& results, const Results& reference) {
    const auto sample = [&] {
        results.reset();
        const auto start = Clock::now();
        for (Index i = 0; i < repetitions; ++i) call();
        const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
        results.verify(reference);
        return elapsed.count();
    };
    // Amortize the clock cost on short batches. Cap calibration work and
    // retain the actual count so the timing is easy to interpret.
    repetitions = 1;
    while (repetitions < 1024 && sample() < 50000.0) repetitions *= 2;
    std::array<double, 7> times{};
    for (auto& time : times) time = sample() / static_cast<double>(repetitions);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

template<class Plan, class Run>
TuningResult<Plan> tune(const Function& f, Dimensions dimensions, Index rows, WorkspaceMode mode,
                        TuningOptions options, MathMode math, Run run) {
    if (options.compilation != Compilation::interpret && options.compilation != Compilation::jit)
        throw std::invalid_argument("Invalid tuning compilation mode");
    const auto bytes = [=](const Plan& p) {
        if constexpr (std::is_same_v<Plan, Accelerator>) return p.workspaceBytes(mode);
        else return p.workspaceBytes();
    };
    const auto prepare = [=](const Plan& p) {
        if constexpr (std::is_same_v<Plan, Accelerator>) return p.createWorkspace(mode);
        else return p.createWorkspace();
    };
    const auto limit = (std::min)(options.maxWorkspaceBytes,
        static_cast<std::uint64_t>((std::numeric_limits<Index>::max)()));
    TuningResult<Plan> result{Plan(f, Backend::scalar, Compilation::interpret, math), {}};
    if (bytes(result.plan) > limit)
        throw std::length_error("Scalar workspace exceeds tuning budget");
    Results reference(dimensions), actual(dimensions);
    double best = (std::numeric_limits<double>::max)();
    const auto compare = [&](const Plan& plan) {
        auto scratch = prepare(plan);
        if (plan.backend() == Backend::scalar) {
            reference.reset();
            run(plan, scratch, reference);
        }
        const auto call = [&] { run(plan, scratch, actual); };
        actual.reset();
        call(); // warm-up
        actual.verify(reference);
        Index repetitions = 0;
        const double time = measure(call, repetitions, actual, reference);
        const auto compilation = plan.compiled() ? Compilation::jit : Compilation::interpret;
        result.timings.push_back({plan.backend(), compilation, bytes(plan),
                                  plan.codeBytes(), repetitions, time});
        if (time < best) {
            best = time;
            result.plan = plan;
        }
    };
    // Check scalar replay before trying to compile any candidate. Only one
    // execution workspace is live at a time, including on 32-bit hosts.
    compare(result.plan);
    for (const auto backend : {Backend::sse2, Backend::avx2, Backend::avx512}) {
        if (!isAvailable(backend)) continue;
        const Plan interpreted(f, backend, Compilation::interpret, math);
        // Dense Hessians can use a partial SIMD group. Ordinary batches
        // smaller than a vector would spend the whole call in scalar replay.
        if (interpreted.width() > rows || bytes(interpreted) > limit) continue;
        compare(interpreted);
        if (options.compilation == Compilation::jit) {
            const Plan native(f, backend, Compilation::jit, math);
            if (native.compiled() && bytes(native) <= limit) compare(native);
        }
    }
    return result;
}
} // namespace

TuningResult<Accelerator> tuneValues(const Function& f, const Vector& inputs, Index rows,
                                     TuningOptions options) {
    return tuneValues(f, inputs, rows, options, MathMode::standard);
}

TuningResult<Accelerator> tuneValues(const Function& f, const Vector& inputs, Index rows,
                                     TuningOptions options, MathMode math) {
    validate(f, inputs, rows, 0);
    return tune<Accelerator>(f, {elements(rows, f.outputCount()), 0, 0}, rows,
        WorkspaceMode::valuesOnly, options, math, [&](const auto& plan, auto& scratch, Results& out) {
            plan.evaluate(scratch, inputs, rows, out.values);
        });
}

TuningResult<Accelerator> tuneGradient(const Function& f, const Vector& inputs, Index rows,
                                       Index output, TuningOptions options) {
    return tuneGradient(f, inputs, rows, output, options, MathMode::standard);
}

TuningResult<Accelerator> tuneGradient(const Function& f, const Vector& inputs, Index rows,
                                       Index output, TuningOptions options, MathMode math) {
    validate(f, inputs, rows, output);
    return tune<Accelerator>(f, {elements(rows, f.outputCount()), inputs.size(), 0}, rows,
        WorkspaceMode::valuesAndGradients, options, math, [&](const auto& plan, auto& scratch, Results& out) {
            plan.evaluate(scratch, inputs, rows, out.values, &out.gradients, output);
        });
}

TuningResult<Accelerator> tuneVjp(const Function& f, const Vector& inputs, Index rows,
                                 const Vector& seeds, TuningOptions options) {
    return tuneVjp(f, inputs, rows, seeds, options, MathMode::standard);
}

TuningResult<Accelerator> tuneVjp(const Function& f, const Vector& inputs, Index rows,
                                 const Vector& seeds, TuningOptions options, MathMode math) {
    validate(f, inputs, rows, 0);
    if (seeds.size() != elements(rows, f.outputCount()))
        throw std::invalid_argument("Wrong tuning seed size");
    return tune<Accelerator>(f, {seeds.size(), inputs.size(), 0}, rows,
        WorkspaceMode::valuesAndGradients, options, math, [&](const auto& plan, auto& scratch, Results& out) {
            plan.evaluateVjp(scratch, inputs, rows, out.values, seeds, out.gradients);
        });
}

TuningResult<JvpAccelerator> tuneJvp(const Function& f, const Vector& inputs,
                                    const Vector& directions, Index rows, TuningOptions options) {
    return tuneJvp(f, inputs, directions, rows, options, MathMode::standard);
}

TuningResult<JvpAccelerator> tuneJvp(const Function& f, const Vector& inputs,
                                    const Vector& directions, Index rows, TuningOptions options, MathMode math) {
    validate(f, inputs, rows, 0);
    if (directions.size() != inputs.size()) throw std::invalid_argument("Wrong tuning direction size");
    const auto count = elements(rows, f.outputCount());
    return tune<JvpAccelerator>(f, {count, 0, count}, rows, WorkspaceMode::valuesAndGradients,
        options, math, [&](const auto& plan, auto& scratch, Results& out) {
            plan.evaluate(scratch, inputs, directions, rows, out.values, out.products);
        });
}

TuningResult<HvpAccelerator> tuneHvp(const Function& f, const Vector& inputs,
                                    const Vector& directions, Index rows,
                                    Index output, TuningOptions options) {
    return tuneHvp(f, inputs, directions, rows, output, options, MathMode::standard);
}

TuningResult<HvpAccelerator> tuneHvp(const Function& f, const Vector& inputs,
                                    const Vector& directions, Index rows,
                                    Index output, TuningOptions options, MathMode math) {
    validate(f, inputs, rows, output);
    if (directions.size() != inputs.size()) throw std::invalid_argument("Wrong tuning direction size");
    return tune<HvpAccelerator>(f, {elements(rows, 1), inputs.size(), inputs.size()}, rows,
        WorkspaceMode::valuesAndGradients, options, math, [&](const auto& plan, auto& scratch, Results& out) {
            plan.evaluate(scratch, inputs, directions, rows, out.values, out.gradients, out.products, output);
        });
}

TuningResult<HvpAccelerator> tuneHessian(const Function& f, const Vector& point,
                                        Index output, TuningOptions options) {
    return tuneHessian(f, point, output, options, MathMode::standard);
}

TuningResult<HvpAccelerator> tuneHessian(const Function& f, const Vector& point,
                                        Index output, TuningOptions options, MathMode math) {
    validate(f, point, 1, output);
    const auto available = point.empty() ? Index{0} : (std::numeric_limits<Index>::max)();
    return tune<HvpAccelerator>(f, {elements(point.size(), point.size()), 0, 0}, available,
        WorkspaceMode::valuesAndGradients, options, math, [&](const auto& plan, auto& scratch, Results& out) {
            plan.hessian(scratch, point, out.values, output);
        });
}

} // namespace adjointforge
