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

static void validateHvp(const Function& f, BatchView batch, ConstBufferView directions,
                        BufferView gradients, BufferView products, Index output) {
    if (output >= f.outputCount()) throw std::out_of_range("HVP output index");
    const auto n = f.inputCount();
    constexpr auto capacity = static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)()) /
                              sizeof(double);
    if (batch.rows > capacity || (n && batch.rows > capacity / n))
        throw std::length_error("HVP dimensions exceed addressable storage");
    const auto size = batch.rows * n;
    if (batch.values.size != batch.rows || batch.inputs.size != size ||
        directions.size != size || gradients.size != size || products.size != size)
        throw std::invalid_argument("Wrong HVP buffer size");
    const auto x = bufferRange(batch.inputs.data, size), d = bufferRange(directions.data, size);
    const auto y = bufferRange(batch.values.data, batch.rows);
    const auto g = bufferRange(gradients.data, size), h = bufferRange(products.data, size);
    if (y.overlaps(x) || g.overlaps(x) || h.overlaps(x) ||
        y.overlaps(d) || g.overlaps(d) || h.overlaps(d) ||
        y.overlaps(g) || y.overlaps(h) || g.overlaps(h))
        throw std::invalid_argument("Overlapping HVP destinations");
}

} // namespace detail

HvpWorkspace::HvpWorkspace(std::shared_ptr<const detail::Execution> plan)
    : plan_(std::move(plan)), scalar_(SecondOrder(plan_->function).createWorkspace()),
      values_(plan_->slots(true)), adjoints_(values_.size()) {
    plan_->initialize(values_, adjoints_);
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
    return 2 * plan_->function.workspaceBytes() + 2 * plan_->hvpSlots() * sizeof(double);
}
HvpWorkspace HvpAccelerator::createWorkspace() const { return HvpWorkspace(plan_); }

void HvpAccelerator::hessian(HvpWorkspace& w, const std::vector<double>& inputs,
                             std::vector<double>& matrix, std::size_t output) const {
    if (w.plan_ != plan_) throw std::invalid_argument("Incompatible HVP workspace");
    const SecondOrder scalar(plan_->function);
    if (!plan_->target.kernel || inputs.empty())
        return scalar.hessian(w.scalar_, inputs, matrix, output);
    scalar.checkHessian(w.scalar_, inputs, matrix, output);
    const detail::DirectionalRows dense{nullptr, matrix.data(), detail::DirectionMode::dense};
    const detail::Block block{plan_->program, w.values_.data(), w.adjoints_.data(),
                              output, plan_->native.get(), inputs.data(), nullptr,
                              nullptr, nullptr, &dense, plan_->math == MathMode::vectorExp};
    try {
        plan_->target.kernel(block);
        return;
    } catch (const std::domain_error&) {
        // The scalar path filters derivative paths for the selected output.
    } catch (const std::overflow_error&) {
        // A speculative derivative can overflow on an unselected path.
    } catch (...) {
        SecondOrder::invalidate(matrix);
        throw;
    }
    scalar.hessian(w.scalar_, inputs, matrix, output);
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
                const detail::Block block{plan_->program, w.values_.data(), w.adjoints_.data(),
                                          output, plan_->native.get(), x, batch.values.data + row,
                                          g, nullptr, &extra, plan_->math == MathMode::vectorExp};
                try {
                    plan_->target.kernel(block);
                    row += lanes;
                    continue;
                } catch (const std::domain_error&) {
                    // A singular derivative can be on an unselected path.
                } catch (const std::overflow_error&) {
                    // Recover exact exception and prefix via scalar replay.
                }
                scalarEnd = row + lanes;
            }
            batch.values.data[row] = scalar.evaluateRow(w.scalar_, x, d, g, h, output);
            ++row;
        }
    } catch (...) {
        const auto missing = std::numeric_limits<double>::quiet_NaN();
        std::fill_n(batch.values.data + row, end - row, missing);
        if (n) {
            std::fill_n(gradients.data + row * n, (end - row) * n, missing);
            std::fill_n(products.data + row * n, (end - row) * n, missing);
        }
        throw;
    }
}

} // namespace adjointforge
