#pragma once

#include "batch.hpp"

namespace adjointforge {

// Optional compiled extension. Linking the header-only core alone still
// provides the ordinary Function and evaluateBatch APIs.
enum class Backend { automatic, scalar, sse2, avx2, avx512 };

enum class Compilation { interpret, jit };

// The approximations are opt-in. Scalar replay always uses standard math.
// vectorMath includes vectorExp plus log, log1p and normal PDF/CDF.
enum class MathMode { standard, vectorExp, vectorMath };

bool isAvailable(Backend target) noexcept;
const char* backendName(Backend target) noexcept;

namespace detail {
struct Execution;
struct ScalarRow;
struct PackedDelete {
    void operator()(double* data) const noexcept;
};
using PackedBuffer = std::unique_ptr<double[], PackedDelete>;
struct ReductionModel;
struct ParallelState;
template<class Model, class Scratch, class Job> struct WorkerPool;
}

class BatchWorkspace {
    friend struct detail::ReductionModel;
    friend class Accelerator;
    std::shared_ptr<const detail::Execution> plan_;
    detail::PackedBuffer values_, adjoints_;
    std::size_t overwritten_ = 0;
    bool prepared_ = false;
    detail::ScalarRow scalar(bool gradients) noexcept;
    void prepare() noexcept;
    BatchWorkspace(std::shared_ptr<const detail::Execution> plan, WorkspaceMode mode);
public:
    bool supportsDerivatives() const noexcept { return adjoints_ != nullptr; }
    BatchWorkspace(BatchWorkspace&&) noexcept = default;
    BatchWorkspace& operator=(BatchWorkspace&&) = delete;
};

class Accelerator {
    friend struct detail::ReductionModel;
    friend class HvpAccelerator;
    explicit Accelerator(const std::shared_ptr<const detail::Execution>& plan) noexcept : plan_(plan) {}
    friend struct detail::WorkerPool<Accelerator, BatchWorkspace, detail::BatchRequest>;
    std::shared_ptr<const detail::Execution> plan_;
    void validate(const BatchWorkspace& scratch, const detail::BatchRequest& job) const;
    void run(BatchWorkspace& scratch, const detail::BatchRequest& job) const;
    void evaluateRange(BatchWorkspace& scratch, const detail::BatchRequest& job,
                       std::size_t begin, std::size_t end) const;
public:
    explicit Accelerator(const Function& function, Backend requested = Backend::automatic,
                         Compilation mode = Compilation::interpret);
    Accelerator(const Function& function, Backend requested, Compilation mode, MathMode math);
    Accelerator(const Accelerator&) = default;
    Accelerator& operator=(const Accelerator&) = default;

    bool compiled() const noexcept;
    std::size_t codeBytes() const noexcept;
    Backend backend() const noexcept;
    MathMode mathMode() const noexcept;
    std::size_t width() const noexcept;
    std::uint64_t workspaceBytes(WorkspaceMode mode = WorkspaceMode::valuesAndGradients) const noexcept;
    // Shared storage for the optional reverse slot map, counted once per plan.
    std::uint64_t mappingBytes() const noexcept;
    BatchWorkspace createWorkspace(WorkspaceMode mode = WorkspaceMode::valuesAndGradients) const;

    void evaluate(BatchWorkspace& scratch, BatchView batch) const;
    void evaluate(BatchWorkspace& scratch, BatchView batch,
                  BufferView gradients, std::size_t output = 0) const;
    void evaluateVjp(BatchWorkspace& scratch, BatchView batch, ConstBufferView seeds,
                     BufferView gradients) const;

    void evaluate(BatchWorkspace& scratch, const std::vector<double>& inputs,
                  std::size_t rows, std::vector<double>& values,
                  std::vector<double>* gradients = nullptr, std::size_t output = 0) const;
    void evaluateVjp(BatchWorkspace& scratch, const std::vector<double>& inputs,
                     std::size_t rows, std::vector<double>& values,
                     const std::vector<double>& seeds, std::vector<double>& gradients) const;
};

} // namespace adjointforge
