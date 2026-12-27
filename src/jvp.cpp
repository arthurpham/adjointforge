#include "jvp_request.hpp"
#include "execution.hpp"

namespace adjointforge {

void JvpAccelerator::validate(const JvpWorkspace& w, const detail::JvpRequest& job) const {
    if (w.plan_ != plan_) throw std::invalid_argument("Incompatible JVP workspace");
    const auto& f = plan_->function;
    const auto& [batch, directions, tangents] = job;
    detail::validateBuffers(f, {batch, std::nullopt, 0});
    if (directions.size != batch.inputs.size || tangents.size != batch.values.size)
        throw std::invalid_argument("Wrong JVP buffer size");
    const auto x = detail::bufferRange(batch.inputs.data, batch.inputs.size);
    const auto y = detail::bufferRange(batch.values.data, batch.values.size);
    const auto d = detail::bufferRange(directions.data, directions.size);
    const auto t = detail::bufferRange(tangents.data, tangents.size);
    if (d.overlaps(y) || t.overlaps(x) || t.overlaps(y) || t.overlaps(d))
        throw std::invalid_argument("Overlapping JVP destinations");
}

JvpWorkspace::JvpWorkspace(std::shared_ptr<const detail::Execution> plan)
    : plan_(std::move(plan)), scalar_(plan_->function.createWorkspace()) {
    const auto slots = plan_->packedSlots();
    if (!slots) return;
    if (slots > packed_.max_size() / 2)
        throw std::length_error("Packed JVP workspace too large");
    const auto offset = static_cast<std::size_t>(slots);
    packed_.resize(2 * offset);
    plan_->initialize(packed_, packed_.data() + offset);
}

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
    return plan_->function.workspaceBytes() + 2 * plan_->packedSlots() * sizeof(double);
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
    std::size_t scalarEnd = 0;
    try {
        while (row < end) {
            const auto* x = n ? batch.inputs.data + row*n : nullptr;
            const auto* d = n ? directions.data + row*n : nullptr;
            auto* y = batch.values.data + row*m;
            auto* t = tangents.data + row*m;
            if (plan_->target.kernel && row >= scalarEnd && end - row >= lanes) {
                const detail::DirectionalRows extra{d, t, detail::DirectionMode::jvp};
                const detail::Block block{plan_->program, w.packed_.data(),
                                          w.packed_.data() + w.packed_.size()/2, 0,
                                          plan_->native.get(), x, y, nullptr, nullptr, &extra, plan_->math == MathMode::vectorExp};
                try {
                    plan_->target.kernel(block);
                    row += lanes;
                    continue;
                } catch (const std::domain_error&) {
                    // Scalar replay ignores singularities on unselected paths.
                } catch (const std::overflow_error&) {
                    // Resolve the precise failure and completed row prefix.
                }
                scalarEnd = row + lanes;
            }
            w.scalar_.setInputs(x, n);
            f.forward(w.scalar_);
            f.directional(w.scalar_, d, t);
            for (std::size_t j = 0; j < m; ++j) y[j] = w.scalar_.value(j);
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
