#pragma once

#include "hvp.hpp"
#include "jvp.hpp"
#include <cstdint>
#include <limits>
#include <vector>

namespace adjointforge {

// A JIT request permits both interpreted and native candidates. The limit
// covers one execution workspace, excluding code, the graph and tuning data.
struct TuningOptions {
    Compilation compilation = Compilation::interpret;
    std::uint64_t maxWorkspaceBytes = (std::numeric_limits<std::uint64_t>::max)();
};

struct BackendTiming {
    Backend backend;
    Compilation compilation;
    std::uint64_t workspaceBytes;
    std::size_t codeBytes;
    std::size_t repetitions;
    double medianNanoseconds; // per complete batch or matrix
};

template<class Plan>
struct TuningResult {
    Plan plan; // The measured winner keeps its generated code alive.
    std::vector<BackendTiming> timings;
};

// Supply a nonempty representative batch. Results and scratch are allocated
// internally and released before returning. Tuning does not change dispatch.
TuningResult<Accelerator> tuneValues(const Function& function, const std::vector<double>& inputs,
                                     std::size_t rows, TuningOptions options = {});
TuningResult<Accelerator> tuneGradient(const Function& function, const std::vector<double>& inputs,
                                       std::size_t rows, std::size_t output = 0,
                                       TuningOptions options = {});
TuningResult<Accelerator> tuneVjp(const Function& function, const std::vector<double>& inputs,
                                 std::size_t rows, const std::vector<double>& seeds,
                                 TuningOptions options = {});
TuningResult<JvpAccelerator> tuneJvp(const Function& function, const std::vector<double>& inputs,
                                    const std::vector<double>& directions, std::size_t rows,
                                    TuningOptions options = {});
TuningResult<HvpAccelerator> tuneHvp(const Function& function, const std::vector<double>& inputs,
                                    const std::vector<double>& directions, std::size_t rows,
                                    std::size_t output = 0, TuningOptions options = {});
TuningResult<HvpAccelerator> tuneHessian(const Function& function, const std::vector<double>& point,
                                        std::size_t output = 0, TuningOptions options = {});

// An explicit policy is a separate argument to preserve the layout of
// the existing by-value TuningOptions and its standard-math entry points.
TuningResult<Accelerator> tuneValues(const Function& function, const std::vector<double>& inputs,
                                     std::size_t rows, TuningOptions options, MathMode math);
TuningResult<Accelerator> tuneGradient(const Function& function, const std::vector<double>& inputs,
                                       std::size_t rows, std::size_t output,
                                       TuningOptions options, MathMode math);
TuningResult<Accelerator> tuneVjp(const Function& function, const std::vector<double>& inputs,
                                 std::size_t rows, const std::vector<double>& seeds,
                                 TuningOptions options, MathMode math);
TuningResult<JvpAccelerator> tuneJvp(const Function& function, const std::vector<double>& inputs,
                                    const std::vector<double>& directions, std::size_t rows,
                                    TuningOptions options, MathMode math);
TuningResult<HvpAccelerator> tuneHvp(const Function& function, const std::vector<double>& inputs,
                                    const std::vector<double>& directions, std::size_t rows,
                                    std::size_t output, TuningOptions options, MathMode math);
TuningResult<HvpAccelerator> tuneHessian(const Function& function, const std::vector<double>& point,
                                        std::size_t output, TuningOptions options, MathMode math);

} // namespace adjointforge
