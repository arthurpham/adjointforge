#include <adjointforge/acceleration.hpp>
#include "cpu.hpp"
#include "dispatch.hpp"

namespace adjointforge {
namespace detail {

// Keep the checked scalar definitions for transcendental functions, scaled
// partials and repeated-operand FMA. This leaves SIMD arithmetic independent
// of any non-standard vector math library.
void laneReverse(const Block& block, Index i, Index width) {
    struct Lane {
        const double* data;
        Index stride;
        double operator[](Index k) const { return data[k * stride]; }
    };
    const auto& nodes = block.program.nodes;
    for (Index j = 0; j < width; ++j) {
        auto* adj = block.adjoints + j;
        const double seed = adj[i * width];
        if (seed == 0.0) continue;
        pullback(nodes, i, Lane{block.values + j, width}, seed, [&](Index k, double delta) {
            if (nodes[k].active) adj[k * width] = checked(adj[k * width] + delta);
        });
    }
}

void laneForward(const Block& block, Index i, Index width) {
    const auto& nodes = block.program.nodes;
    const auto& n = nodes[i];
    auto* v = block.values;
    for (Index j = 0; j < width; ++j)
        v[i * width + j] = checked(compute(n, v[n.a * width + j], v[n.b * width + j],
                                           v[n.c * width + j], nodes[n.b].active));
}

struct Target {
    Backend backend;
    Index width;
    Kernel kernel;
};

static Target resolve(Backend requested) noexcept {
    [[maybe_unused]] const auto cpu = cpuFeatures();
    const bool automatic = requested == Backend::automatic;
#ifdef AF_HAVE_AVX512
    if ((automatic || requested == Backend::avx512) && cpu.avx512)
        return {Backend::avx512, 8, runAvx512};
#endif
#ifdef AF_HAVE_AVX2
    if ((automatic || requested == Backend::avx2) && cpu.avx2)
        return {Backend::avx2, 4, runAvx2};
#endif
#ifdef AF_HAVE_SSE2
    if ((automatic || requested == Backend::sse2) && cpu.sse2)
        return {Backend::sse2, 2, runSse2};
#endif
    (void)automatic;
    return {Backend::scalar, 1, nullptr};
}

struct Execution {
    Function function;
    Target target;

    std::shared_ptr<const NativePlan> native;

    Execution(const Function& f, const Program& p, Backend request, Compilation mode)
        : function(f), target(resolve(request)) {
#ifdef AF_ENABLE_JIT
        if (mode == Compilation::jit && target.kernel) native = compileNative(p, target.width);
#else
        (void)p;
        (void)mode;
#endif
    }

    std::uint64_t packedSlots() const noexcept {
        if (!target.kernel) return 0;
        const auto nodes = static_cast<std::uint64_t>(function.nodeCount());
        return (nodes + (native ? 1u : 0u)) * target.width;
    }

    Index slots() const {
        const auto count = packedSlots();
        if (count > std::vector<double>().max_size())
            throw std::length_error("Packed workspace too large");
        return static_cast<Index>(count);
    }
};

} // namespace detail

bool isAvailable(Backend target) noexcept {
    return target == Backend::automatic || detail::resolve(target).backend == target;
}

const char* backendName(Backend target) noexcept {
    switch (target) {
    case Backend::scalar: return "scalar";
    case Backend::automatic: return "automatic";
    case Backend::sse2: return "SSE2";
    case Backend::avx2: return "AVX2";
    case Backend::avx512: return "AVX-512";
    }
    return "unknown";
}

Accelerator::Accelerator(const Function& f, Backend requested, Compilation mode)
    : plan_(std::make_shared<const detail::Execution>(f, *f.program_, requested, mode)) {}

bool Accelerator::compiled() const noexcept { return plan_->native != nullptr; }
std::size_t Accelerator::codeBytes() const noexcept { return compiled() ? plan_->native->bytes : 0; }

Backend Accelerator::backend() const noexcept { return plan_->target.backend; }
std::size_t Accelerator::width() const noexcept { return plan_->target.width; }

std::uint64_t Accelerator::workspaceBytes(WorkspaceMode mode) const noexcept {
    const auto packed = plan_->packedSlots() * sizeof(double);
    return plan_->function.workspaceBytes(mode) +
           (mode == WorkspaceMode::valuesOnly ? packed : packed * 2);
}

BatchWorkspace::BatchWorkspace(std::shared_ptr<const detail::Execution> plan, WorkspaceMode mode)
    : plan_(std::move(plan)), scalar_(plan_->function.createWorkspace(mode)),
      values_(plan_->slots()), adjoints_(scalar_.supportsDerivatives() ? values_.size() : 0) {}

BatchWorkspace Accelerator::createWorkspace(WorkspaceMode mode) const {
    BatchWorkspace scratch(plan_, mode);
    if (compiled()) {
        // Generated regions use only slot addresses. Constants are immutable
        // across evaluations and a dedicated -0.0 vector flips sign bits.
        const auto& nodes = plan_->function.program_->nodes;
        for (detail::Index i = 0; i < nodes.size(); ++i)
            if (nodes[i].op == detail::Op::constant)
                std::fill_n(scratch.values_.data() + i * width(), width(), nodes[i].literal);
        const auto extra = nodes.size() * width();
        std::fill_n(scratch.values_.data() + extra, width(), -0.0);
        // The adjoint clear stops at the last graph slot. Preserve the
        // packed unit vector across calls for log1p and tan pullbacks.
        if (!scratch.adjoints_.empty())
            std::fill_n(scratch.adjoints_.data() + extra, width(), 1.0);
    }
    return scratch;
}

void Accelerator::evaluate(BatchWorkspace& w, const std::vector<double>& inputs,
                           std::size_t rows, std::vector<double>& values,
                           std::vector<double>* gradients, std::size_t output) const {
    run(w, detail::vectorBatch(inputs, rows, values, gradients, output));
}

void Accelerator::evaluateVjp(BatchWorkspace& w, const std::vector<double>& inputs,
                              std::size_t rows, std::vector<double>& values,
                              const std::vector<double>& seeds, std::vector<double>& gradients) const {
    run(w, detail::vectorBatch(inputs, rows, values, &gradients, 0, &seeds));
}

void Accelerator::evaluate(BatchWorkspace& w, BatchView batch) const {
    run(w, {batch, std::nullopt, 0});
}

void Accelerator::evaluate(BatchWorkspace& w, BatchView batch, BufferView gradients,
                           std::size_t output) const {
    run(w, {batch, gradients, output});
}

void Accelerator::evaluateVjp(BatchWorkspace& w, BatchView batch, ConstBufferView seeds,
                              BufferView gradients) const {
    run(w, {batch, gradients, 0, seeds});
}

void Accelerator::run(BatchWorkspace& w, const detail::BatchRequest& job) const {
    validate(w, job);
    evaluateRange(w, job, 0, job.batch.rows);
}

void Accelerator::validate(const BatchWorkspace& w, const detail::BatchRequest& job) const {
    if (w.plan_ != plan_) throw std::invalid_argument("Incompatible accelerator workspace");
    detail::validateBatch(plan_->function, w.scalar_, job);
}

// The complete batch is checked before any worker receives its partition.
// A scalar retry writes only within [row, end), even on failure.
void Accelerator::evaluateRange(BatchWorkspace& w, const detail::BatchRequest& job,
                                std::size_t row, std::size_t end) const {
    const auto* inputs = job.batch.inputs.data;
    auto* values = job.batch.values.data;
    auto* gradients = job.gradients ? job.gradients->data : nullptr;
    const auto& f = plan_->function;
    const auto& p = *f.program_;
    const auto lanes = width();
    const auto m = f.outputCount();
    if (plan_->target.kernel) {
        detail::Block block{p, w.values_.data(), job.gradients ? w.adjoints_.data() : nullptr,
                            job.output, plan_->native.get(), nullptr};
        // Publish only complete, successful blocks. If any lane failed,
        // replay the current block in row order for the precise exception
        // and the same valid prefix / NaN suffix as evaluateBatch.
        try {
            for (; end - row >= lanes; row += lanes) {
                for (std::size_t i = 0; i < p.inputs; ++i)
                    for (std::size_t j = 0; j < lanes; ++j)
                        block.values[i * lanes + j] = detail::inputValue(inputs[(row + j) * p.inputs + i]);
                if (job.seeds) block.seeds = job.seeds->data + row * m;
                plan_->target.kernel(block);
                for (std::size_t i = 0; i < m; ++i)
                    for (std::size_t j = 0; j < lanes; ++j)
                        values[(row + j) * m + i] = block.values[p.outputs[i] * lanes + j];
                if (gradients)
                    for (std::size_t i = 0; i < p.inputs; ++i)
                        for (std::size_t j = 0; j < lanes; ++j)
                            gradients[(row + j) * p.inputs + i] = block.adjoints[i * lanes + j];
            }
        } catch (const std::domain_error&) {
            // Recover from the first unpublished row below.
        } catch (const std::overflow_error&) {
            // The scalar path distinguishes domain errors and overflow.
        } catch (...) {
            // Even failure to allocate an exception must not leave the
            // unfinished partition looking valid.
            detail::invalidateRows(f, row, end, job);
            throw;
        }
    }
    if (row < end)
        detail::scalarRows(f, w.scalar_, job, row, end);
}

} // namespace adjointforge
