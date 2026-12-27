#include "execution.hpp"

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

Accelerator::Accelerator(const Function& f, Backend backend, Compilation mode)
    : Accelerator(f, backend, mode, MathMode::standard) {}

Accelerator::Accelerator(const Function& f, Backend backend, Compilation mode, MathMode math)
    : plan_(std::make_shared<const detail::Execution>(f, *f.program_, backend, mode,
                                                     detail::Sweeps::firstOrder, math)) {}

MathMode Accelerator::mathMode() const noexcept { return plan_->math; }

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
    plan_->initialize(scratch.values_, scratch.adjoints_);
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
                            job.output, plan_->native.get(), nullptr, nullptr, nullptr, nullptr,
                            nullptr, plan_->math == MathMode::vectorExp};
        // Publish only complete, successful blocks. If any lane failed,
        // replay the current block in row order for the precise exception
        // and the same valid prefix / NaN suffix as evaluateBatch.
        try {
            for (; end - row >= lanes; row += lanes) {
                block.rowInputs = p.inputs ? inputs + row * p.inputs : nullptr;
                block.rowOutputs = values + row * m;
                if (gradients) block.rowGradients = gradients + row * p.inputs;
                if (job.seeds) block.seeds = job.seeds->data + row * m;
                plan_->target.kernel(block);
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
