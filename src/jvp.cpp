#include "jvp_request.hpp"
#include "execution.hpp"

namespace adjointforge {

void JvpAccelerator::validate(const JvpWorkspace& w, const detail::JvpRequest& job) const {
    if (w.plan_ != plan_) throw std::invalid_argument("Incompatible JVP workspace");
    detail::validateDirectional(plan_->function, job.batch, job.directions, job.tangents);
}

JvpWorkspace::JvpWorkspace(std::shared_ptr<const detail::Execution> plan)
    : plan_(std::move(plan)), packed_(detail::packedBuffer(2 * plan_->batchSlots(false))) {}

JvpAccelerator::JvpAccelerator(const Function& f, Backend backend, Compilation mode)
    : JvpAccelerator(f, backend, mode, MathMode::standard) {}

JvpAccelerator::JvpAccelerator(const Function& f, Backend backend, Compilation mode, MathMode math)
    : plan_(std::make_shared<const detail::Execution>(f, *f.program_, backend, mode,
                                                     detail::Sweeps::jvp, math)) {}

MathMode JvpAccelerator::mathMode() const noexcept { return plan_->math; }

Backend JvpAccelerator::backend() const noexcept { return plan_->target.backend; }
std::size_t JvpAccelerator::width() const noexcept { return plan_->target.width; }
bool JvpAccelerator::compiled() const noexcept { return plan_->native != nullptr; }
bool JvpAccelerator::compiledJvp() const noexcept {
    return compiled() && plan_->native->tangent.size() > 1; // Exclude the sentinel.
}
std::size_t JvpAccelerator::codeBytes() const noexcept { return compiled() ? plan_->native->bytes : 0; }
std::uint64_t JvpAccelerator::workspaceBytes() const noexcept {
    return 2 * plan_->batchSlots(false) * sizeof(double);
}
JvpWorkspace JvpAccelerator::createWorkspace() const { return JvpWorkspace(plan_); }

void JvpAccelerator::evaluate(JvpWorkspace& w, const std::vector<double>& inputs,
                              const std::vector<double>& directions, std::size_t rows,
                              std::vector<double>& values, std::vector<double>& tangents) const {
    const auto job = detail::vectorJvp(inputs, directions, rows, values, tangents);
    validate(w, job);
    evaluateRange(w, job, 0, rows);
}

void JvpAccelerator::evaluate(JvpWorkspace& w, BatchView batch, ConstBufferView directions,
                              BufferView tangents) const {
    const detail::JvpRequest job{batch, directions, tangents};
    validate(w, job);
    evaluateRange(w, job, 0, batch.rows);
}

void JvpAccelerator::evaluateRange(JvpWorkspace& w, const detail::JvpRequest& job,
                                   std::size_t row, std::size_t end) const {
    const auto& f = plan_->function;
    const auto& [batch, directions, tangents] = job;
    const auto n = f.inputCount(), m = f.outputCount(), lanes = width();
    auto* primal = w.packed_.get();
    const auto offset = static_cast<std::size_t>(plan_->batchSlots(false));
    if (!w.prepared_ && plan_->target.kernel && end - row >= lanes) {
        plan_->initialize(primal, primal + offset, primal + offset);
        w.prepared_ = true;
        w.overwritten_ = false;
    }
    std::size_t scalarEnd = 0;
    try {
        while (row < end) {
            const auto* x = n ? batch.inputs.data + row*n : nullptr;
            const auto* d = n ? directions.data + row*n : nullptr;
            auto* y = batch.values.data + row*m;
            auto* t = tangents.data + row*m;
            if (plan_->target.kernel && row >= scalarEnd && end - row >= lanes) {
                const detail::DirectionalRows extra{d, t, detail::DirectionMode::jvp};
                if (w.overwritten_) {
                    plan_->constants(primal, 1 + (2*f.nodeCount()-1)/lanes);
                    w.overwritten_ = false;
                }
                const detail::Block block{plan_->program, primal, primal + offset, 0,
                                          plan_->native.get(), x, y, nullptr, nullptr, &extra, plan_->math};
                if (plan_->tryPacked(block)) {
                    row += lanes;
                    continue;
                }
                scalarEnd = row + lanes;
            }
            // Keep the packed tangent area intact. Native passive
            // tangents must still read zero when SIMD resumes.
            w.overwritten_ = plan_->native != nullptr;
            const auto& p = plan_->program;
            detail::rowInputs(p, primal, x);
            detail::rowForward(p, primal);
            for (std::size_t j = 0; j < n; ++j) detail::inputValue(d[j]);
            detail::rowDirectional(p, primal, primal + f.nodeCount(), d, t);
            for (std::size_t j = 0; j < m; ++j) y[j] = primal[p.outputs[j]];
            ++row;
        }
    } catch (...) {
        const auto missing = std::numeric_limits<double>::quiet_NaN();
        const auto count = (end - row) * m;
        std::fill_n(batch.values.data + row*m, count, missing);
        std::fill_n(tangents.data + row*m, count, missing);
        throw;
    }
}

} // namespace adjointforge
