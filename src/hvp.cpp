#include "hvp_request.hpp"
#include "execution.hpp"

namespace adjointforge {
namespace detail {

namespace {
struct Strided {
    const double* data;
    Index stride;
    double operator[](Index k) const { return data[k * stride]; }
};
} // namespace

// Rare and range-sensitive primitives use the scalar rules in place.
void laneTangent(const Block& block, Index i, Index width, double* d) {
    for (Index j = 0; j < width; ++j) {
        d[i * width + j] = checked(tangentNode(block.program, i, Strided{block.values + j, width},
                                           Strided{d + j, width}));
    }
}

void laneCurvature(const Block& block, Index i, Index width, const double* d, double* db) {
    const auto& nodes = block.program.nodes;
    for (Index j = 0; j < width; ++j) {
        const double seed = block.adjoints[i * width + j];
        if (!seed) continue;
        addCurvature(nodes, i, Strided{block.values + j, width}, Strided{d + j, width}, seed,
                     [&](Index k, double term) {
                         if (nodes[k].active) {
                             auto& dest = db[k * width + j];
                             dest = checked(dest + term);
                         }
                     });
    }
}

} // namespace detail

HvpWorkspace::HvpWorkspace(std::shared_ptr<const detail::Execution> plan)
    : plan_(std::move(plan)), values_(detail::packedBuffer(plan_->hvpSlots())),
      adjoints_(detail::packedBuffer(plan_->hvpSlots())) {}

void HvpWorkspace::prepare() noexcept {
    if (prepared_) return;
    plan_->initialize(values_.get(), adjoints_.get(),
                      values_.get() + static_cast<std::size_t>(plan_->packedSlots()));
    prepared_ = true;
}

detail::SecondOrderRow HvpWorkspace::scalar() noexcept {
    const auto n = plan_->function.nodeCount();
    auto* adj = adjoints_.get();
    if (!plan_->target.kernel) return {values_.get(), adj, values_.get() + n, adj + n};

    // Both adjoint arrays are cleared on every packed sweep. Each has
    // room for two scalar arrays without touching the unit vector between
    // them, the immutable primal constants or the passive tangent zeros.
    auto* curvature = adj + static_cast<std::size_t>(plan_->packedSlots());
    return {adj, adj + n, curvature, curvature + n};
}

HvpAccelerator::HvpAccelerator(const Function& f, Backend backend, Compilation mode)
    : HvpAccelerator(f, backend, mode, MathMode::standard) {}

HvpAccelerator::HvpAccelerator(const Function& f, Backend backend, Compilation mode, MathMode math)
    : plan_(std::make_shared<const detail::Execution>(f, *f.program_, backend, mode,
                                                     detail::Sweeps::hvp, math)) {}

MathMode HvpAccelerator::mathMode() const noexcept { return plan_->math; }

Backend HvpAccelerator::backend() const noexcept { return plan_->target.backend; }
std::size_t HvpAccelerator::width() const noexcept { return plan_->target.width; }
bool HvpAccelerator::compiled() const noexcept { return plan_->native != nullptr; }
bool HvpAccelerator::compiledHvp() const noexcept {
    // Each list includes a sentinel.
    return compiled() && (plan_->native->tangent.size() > 1 || plan_->native->curvature.size() > 1);
}
std::size_t HvpAccelerator::codeBytes() const noexcept { return compiled() ? plan_->native->bytes : 0; }
std::uint64_t HvpAccelerator::workspaceBytes() const noexcept {
    return 2 * plan_->hvpSlots() * sizeof(double);
}
HvpWorkspace HvpAccelerator::createWorkspace() const { return HvpWorkspace(plan_); }

void HvpAccelerator::hessian(HvpWorkspace& w, const std::vector<double>& inputs,
                             std::vector<double>& matrix, std::size_t output) const {
    if (w.plan_ != plan_) throw std::invalid_argument("Incompatible HVP workspace");
    const SecondOrder scalar(plan_->function);
    scalar.checkHessian(inputs, matrix, output);
    if (!plan_->target.kernel || inputs.empty())
        return scalar.hessianRows(w.scalar(), inputs, matrix, output);
    w.prepare();
    const detail::DirectionalRows dense{nullptr, matrix.data(), detail::DirectionMode::dense};
    const detail::Block block{plan_->program, w.values_.get(), w.adjoints_.get(),
                              output, plan_->native.get(), inputs.data(), nullptr,
                              nullptr, nullptr, &dense, plan_->math};
    try {
        if (plan_->tryPacked(block)) return;
    } catch (...) {
        SecondOrder::invalidate(matrix);
        throw;
    }
    scalar.hessianRows(w.scalar(), inputs, matrix, output);
}

void HvpAccelerator::evaluate(HvpWorkspace& w, const std::vector<double>& inputs,
                              const std::vector<double>& directions, std::size_t rows,
                              std::vector<double>& values, std::vector<double>& gradients,
                              std::vector<double>& products, std::size_t output) const {
    const auto job = detail::vectorHvp(inputs, directions, rows, values, gradients, products, output);
    validate(w, job);
    evaluateRange(w, job, 0, rows);
}

void HvpAccelerator::evaluate(HvpWorkspace& w, BatchView batch, ConstBufferView directions,
                              BufferView gradients, BufferView products, std::size_t output) const {
    const detail::HvpRequest job{batch, directions, gradients, products, output};
    validate(w, job);
    evaluateRange(w, job, 0, batch.rows);
}

void HvpAccelerator::validate(const HvpWorkspace& w, const detail::HvpRequest& job) const {
    if (w.plan_ != plan_) throw std::invalid_argument("Incompatible HVP workspace");
    detail::validateHvp(plan_->function, job.batch, job.directions, job.gradients,
                        job.products, job.output);
}

// A caller validates the entire request before any worker starts writing.
// A failing worker can only invalidate its own half-open range.
void HvpAccelerator::evaluateRange(HvpWorkspace& w, const detail::HvpRequest& job,
                                   std::size_t row, std::size_t end) const {
    const auto& [batch, directions, gradients, products, output] = job;
    const auto& f = plan_->function;
    const auto n = f.inputCount(), lanes = width();
    const SecondOrder scalar(f);
    if (plan_->target.kernel && end - row >= lanes) w.prepare();
    std::size_t scalarEnd = 0;
    try {
        while (row < end) {
            const auto offset = row * n;
            const auto* x = n ? batch.inputs.data + offset : nullptr;
            const auto* d = n ? directions.data + offset : nullptr;
            auto* g = n ? gradients.data + offset : nullptr;
            auto* h = n ? products.data + offset : nullptr;
            if (row >= scalarEnd && plan_->target.kernel && end - row >= lanes) {
                const detail::DirectionalRows extra{d, h};
                const detail::Block block{plan_->program, w.values_.get(), w.adjoints_.get(),
                                          output, plan_->native.get(), x, batch.values.data + row,
                                          g, nullptr, &extra, plan_->math};
                if (plan_->tryPacked(block)) {
                    row += lanes;
                    continue;
                }
                scalarEnd = row + lanes;
            }
            batch.values.data[row] = scalar.evaluateRow(w.scalar(), x, d, g, h, output);
            ++row;
        }
    } catch (...) {
        detail::invalidateHvp(n, job, row, end);
        throw;
    }
}

} // namespace adjointforge
