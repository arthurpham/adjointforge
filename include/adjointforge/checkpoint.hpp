#pragma once

#include "compact.hpp"
#include "detail/curvature.hpp"
#include "detail/hvp_request.hpp"

namespace adjointforge {
namespace detail {

struct CheckpointSchedule : ValueSchedule {
    Index block, blocks;
    CheckpointSchedule(const Function& f, const Program& p, Index requested)
        : ValueSchedule(f, p), block(0), blocks(1) {
        const Index count = p.nodes.size() - p.inputs;
        if (!count) return;
        if (requested) {
            block = (std::min)(count, requested);
        } else {
            // Balance the local replay buffer with snapshots of all live slots.
            // Round to whole blocks and prefer a single block if it is cheaper.
            const double estimate = std::sqrt(static_cast<double>(count) * static_cast<double>(slots));
            const Index target = static_cast<Index>((std::min)(std::ceil(estimate),
                                                               static_cast<double>(count)));
            const Index groups = 1 + (count - 1) / target;
            block = 1 + (count - 1) / groups;
            if (static_cast<std::uint64_t>(groups - 1) * slots >= count - block) block = count;
        }
        blocks = 1 + (count - 1) / block;
        constexpr auto capacity = static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)()) /
                                  sizeof(double);
        if (block > capacity || blocks > (capacity - block) / slots)
            throw std::length_error("Checkpoint workspace exceeds addressable storage");
    }
};

} // namespace detail

class CheckpointWorkspace {
    friend class CheckpointPlan;
    friend class SparseJacobian;
    friend class CheckpointHvpWorkspace;
    std::shared_ptr<const detail::CheckpointSchedule> plan_;
    std::vector<double> live_, saved_, local_;

    explicit CheckpointWorkspace(std::shared_ptr<const detail::CheckpointSchedule> plan)
        : plan_(std::move(plan)), live_(plan_->slots),
          saved_((plan_->blocks - 1) * plan_->slots), local_(plan_->block) {}
public:
    CheckpointWorkspace(CheckpointWorkspace&&) noexcept = default;
    CheckpointWorkspace& operator=(CheckpointWorkspace&&) noexcept = default;
};

class CheckpointHvpWorkspace {
    friend class CheckpointPlan;
    CheckpointWorkspace primal_, tangent_;
    detail::CompactPaths paths_;

    explicit CheckpointHvpWorkspace(const std::shared_ptr<const detail::CheckpointSchedule>& plan)
        : primal_(plan), tangent_(plan), paths_(*plan, true) {}
public:
    CheckpointHvpWorkspace(CheckpointHvpWorkspace&&) noexcept = default;
    CheckpointHvpWorkspace& operator=(CheckpointHvpWorkspace&&) noexcept = default;
};

// Gradient, vector-Jacobian and Hessian-vector products with bounded block storage.
class CheckpointPlan {
    friend class SparseJacobian;
    friend struct detail::WorkerPool<CheckpointPlan, CheckpointWorkspace, detail::BatchRequest>;
    friend struct detail::WorkerPool<CheckpointPlan, CheckpointHvpWorkspace, detail::HvpRequest>;
    using Index = detail::Index;
    std::shared_ptr<const detail::CheckpointSchedule> plan_;

    explicit CheckpointPlan(std::shared_ptr<const detail::CheckpointSchedule> plan)
        : plan_(std::move(plan)) {}

    // Prior operands still live at the start of this block occupy distinct
    // checkpoint slots. Local values stay available until its pullback ends.
    template<class Slots>
    struct Block {
        const Slots& slot;
        const double* prior;
        double* local;
        Index begin, end;
        double operator[](Index i) const {
            return i < begin ? prior[slot[i]] : local[i - begin];
        }
        void forward(const detail::Program& p) const {
            for (Index i = begin; i < end; ++i)
                local[i - begin] = detail::scheduledValue(p, i, *this);
        }
    };

    template<class Slots>
    Block<Slots> block(const CheckpointWorkspace& w, const Slots& slot,
                       const double* initial, Index k, double* local) const {
        const Index begin = plan_->function.inputCount() + k * plan_->block;
        const auto* prior = k ? w.saved_.data() + (k - 1) * plan_->slots : initial;
        return {slot, prior, local, begin,
                begin + (std::min)(plan_->block, plan_->function.nodeCount() - begin)};
    }

    template<class Slots>
    Block<Slots> block(CheckpointWorkspace& w, const Slots& slot,
                       const double* initial, Index k) const {
        return block(w, slot, initial, k, w.local_.data());
    }

    template<class Slots>
    void save(CheckpointWorkspace& w, const Block<Slots>& part, Index k) const {
        auto& live = w.live_;
        for (Index i = part.begin; i < part.end; ++i) live[part.slot[i]] = part[i];
        if (k + 1 < plan_->blocks)
            std::copy_n(live.data(), live.size(), w.saved_.data() + k * live.size());
    }

    template<class Slots>
    static auto accumulator(const detail::Program& p, const Slots& slot, std::vector<double>& live) {
        return [&](Index id, double delta) {
            if (!p.nodes[id].active) return;
            auto& dest = live[slot[id]];
            dest = detail::checked(dest + delta);
        };
    }

    template<class Slots>
    void forward(CheckpointWorkspace& w, const Slots& slot,
                 const double* inputs, double* values) const {
        const auto& p = *plan_->function.program_;
        auto& live = w.live_;
        for (Index j = 0; j < p.inputs; ++j) live[j] = detail::inputValue(inputs[j]);
        for (Index k = 0; k < plan_->blocks; ++k) {
            const auto part = block(w, slot, inputs, k);
            part.forward(p);
            save(w, part, k);
        }
        if (values)
            for (Index j = 0; j < p.outputs.size(); ++j) values[j] = live[slot[p.outputs[j]]];
    }

    template<class Slots>
    void row(CheckpointWorkspace& w, const Slots& slot, const double* inputs, double* values,
             double* gradient, const double* seeds, Index output) const {
        forward(w, slot, inputs, values);
        reverse(w, slot, inputs, gradient, seeds, output, true);
    }

    template<class Slots>
    void reverse(CheckpointWorkspace& w, const Slots& slot, const double* inputs,
                 double* gradient, const double* seeds, Index output, bool lastResident) const {
        const auto& p = *plan_->function.program_;
        auto& live = w.live_;
        // Reuse the same slots for adjoints in reverse lifetime order.
        std::fill(live.begin(), live.end(), 0.0);
        // Output slots remain live to the end of replay. A later
        // operation cannot contribute to an earlier seeded output.
        Index stop = 0;
        if (seeds) {
            for (Index j = 0; j < p.outputs.size(); ++j) {
                const auto weight = detail::inputValue(seeds[j]);
                auto& dest = live[slot[p.outputs[j]]];
                dest = detail::checked(dest + weight);
                if (weight != 0.0) stop = (std::max)(stop, p.outputs[j] + 1);
            }
        } else {
            live[slot[p.outputs[output]]] = 1.0;
            stop = p.outputs[output] + 1;
        }
        propagate(w, slot, inputs, live, w.local_.data(), lastResident, stop);
        if (gradient) std::copy_n(live.data(), p.inputs, gradient);
    }

    // Colored reverse sweeps can share the saved boundaries. Each worker
    // has private adjoints and its own block for any recomputation.
    template<bool grouped = false, class Slots>
    void propagate(const CheckpointWorkspace& w, const Slots& slot, const double* inputs,
                   std::vector<double>& live, double* local, bool lastResident, Index stop) const {
        const auto& p = *plan_->function.program_;
        const auto add = accumulator(p, slot, live);
        const Index blocks = stop <= p.inputs ? 0 : 1 + (stop - 1 - p.inputs)/plan_->block;
        for (Index k = blocks; k-- > 0;) {
            auto part = block(w, slot, inputs, k, local);
            part.end = (std::min)(part.end, stop);
            if (!lastResident || k + 1 < plan_->blocks) {
                // A sparse color can skip entire independent subgraphs.
                // Match the reverse loop's clearing of signed zeros.
                if constexpr (grouped) {
                    while (part.end != part.begin && live[slot[part.end-1]] == 0.0) {
                        --part.end;
                        live[slot[part.end]] = 0.0;
                    }
                    if (part.end == part.begin) continue;
                }
                part.forward(p);
            }
            for (Index i = part.end; i-- > part.begin;) {
                const double seed = live[slot[i]];
                // A last-use operand may have donated this very slot.
                live[slot[i]] = 0.0;
                if (seed != 0.0 && p.nodes[i].active)
                    detail::pullback(p.nodes, i, part, seed, add);
            }
        }
    }

    template<class Slots>
    double hvpRow(CheckpointHvpWorkspace& w, const Slots& slot, const double* inputs,
                  const double* directions, double* gradient, double* product, Index output,
                  bool samePoint = false) const {
        const auto& p = *plan_->function.program_;
        auto& bar = w.primal_.live_;
        auto& db = w.tangent_.live_;
        for (Index j = 0; j < p.inputs; ++j) db[j] = detail::inputValue(directions[j]);
        for (Index j = 0; j < p.inputs; ++j) bar[j] = detail::inputValue(inputs[j]);
        // All columns of one Hessian use identical branches and output.
        if (!samePoint) {
            w.paths_.prepare(p, slot, bar.data(), &p.outputs[output]);
            if (plan_->branches && p.inputs) std::copy_n(inputs, p.inputs, bar.data());
        }
        const auto forward = [&](const Block<Slots>& v, const Block<Slots>& d) {
            if (!samePoint || plan_->blocks > 1) v.forward(p);
            for (Index i = v.begin; i < v.end; ++i) {
                d.local[i - d.begin] = p.nodes[i].active && w.paths_.needed(i)
                    ? detail::checked(detail::tangentNode(p, i, v, d)) : 0.0;
            }
        };
        try {
            for (Index k = 0; k < plan_->blocks; ++k) {
                const auto v = block(w.primal_, slot, inputs, k);
                const auto d = block(w.tangent_, slot, directions, k);
                forward(v, d);
                save(w.primal_, v, k);
                save(w.tangent_, d, k);
            }

            // The checkpoints reconstruct both factors of each local
            // pullback. Reuse the two live arrays for its adjoint and
            // directional derivative, freeing both before updating operands.
            const auto target = slot[p.outputs[output]];
            const double value = bar[target];
            std::fill(bar.begin(), bar.end(), 0.0);
            std::fill(db.begin(), db.end(), 0.0);
            bar[target] = 1.0;
            const auto add = accumulator(p, slot, bar);
            const auto addSecond = accumulator(p, slot, db);
            // The chosen output stays live through the end of replay.
            // No later operation can feed its reverse sweep.
            const auto root = p.outputs[output];
            const Index blocks = root < p.inputs ? 0 : 1 + (root - p.inputs)/plan_->block;
            for (Index k = blocks; k-- > 0;) {
                auto v = block(w.primal_, slot, inputs, k);
                const auto d = block(w.tangent_, slot, directions, k);
                v.end = (std::min)(v.end, root + 1);
                if (k + 1 < plan_->blocks) forward(v, d);
                for (Index i = v.end; i-- > v.begin;) {
                    const auto id = slot[i];
                    const double seed = bar[id], delta = db[id];
                    bar[id] = db[id] = 0.0;
                    if (!p.nodes[i].active) continue;
                    if (seed != 0.0) detail::pullback(p.nodes, i, v, seed, add);
                    if (delta != 0.0) detail::pullback(p.nodes, i, v, delta, addSecond);
                    if (seed != 0.0) detail::addCurvature(p.nodes, i, v, d, seed, addSecond);
                }
            }
            if (p.inputs) {
                if (gradient) std::copy_n(bar.data(), p.inputs, gradient);
                std::copy_n(db.data(), p.inputs, product);
            }
            return value;
        } catch (...) {
            // SecondOrder evaluates the full primal and gradient first.
            // Recover their exception precedence without a full-size tape.
            row(w.primal_, slot, inputs, nullptr, nullptr, nullptr, output);
            throw;
        }
    }

    static constexpr Index width() noexcept { return 1; }

    void validate(const CheckpointHvpWorkspace& w, const detail::HvpRequest& job) const {
        if (w.primal_.plan_ != plan_) throw std::invalid_argument("Incompatible checkpoint HVP workspace");
        const auto& batch = job.batch;
        const auto& f = plan_->function;
        detail::validateHvp(f, batch, job.directions, job.gradients, job.products, job.output);
    }
    void evaluateRange(CheckpointHvpWorkspace& w, const detail::HvpRequest& job,
                       Index r, Index end) const {
        const auto& batch = job.batch;
        const auto n = plan_->function.inputCount();
        try {
            std::visit([&](const auto& slots) {
                for (; r < end; ++r)
                    batch.values.data[r] = hvpRow(w, slots, n ? batch.inputs.data + r*n : nullptr,
                        n ? job.directions.data + r*n : nullptr, n ? job.gradients.data + r*n : nullptr,
                        n ? job.products.data + r*n : nullptr, job.output);
            }, plan_->mapping);
        } catch (...) {
            detail::invalidateHvp(n, job, r, end);
            throw;
        }
    }

    void validate(const CheckpointWorkspace& w, const detail::BatchRequest& job) const {
        if (w.plan_ != plan_) throw std::invalid_argument("Incompatible checkpoint workspace");
        const auto& f = plan_->function;
        detail::validateBuffers(f, job);
    }
    void evaluateRange(CheckpointWorkspace& w, const detail::BatchRequest& job,
                       Index r, Index end) const {
        if (!job.gradients) return valuePlan().valuesRange(w.live_, job, r, end);
        const auto& f = plan_->function;
        const auto n = f.inputCount(), m = f.outputCount();
        try {
            std::visit([&](const auto& slots) {
                for (; r < end; ++r)
                    row(w, slots, n ? job.batch.inputs.data + r*n : nullptr,
                        job.batch.values.data + r*m, n ? job.gradients->data + r*n : nullptr,
                        job.seeds ? job.seeds->data + r*m : nullptr, job.output);
            }, plan_->mapping);
        } catch (...) {
            detail::invalidateRows(f, r, end, job);
            throw;
        }
    }

    void runHvp(CheckpointHvpWorkspace& w, const detail::HvpRequest& job) const {
        validate(w, job);
        evaluateRange(w, job, 0, job.batch.rows);
    }
    void run(CheckpointWorkspace& w, const detail::BatchRequest& job) const {
        validate(w, job);
        evaluateRange(w, job, 0, job.batch.rows);
    }

public:
    // Zero selects an automatic block size. Inputs are never recomputed.
    explicit CheckpointPlan(const Function& f, Index blockSize = 0)
        : plan_(std::make_shared<const detail::CheckpointSchedule>(f, *f.program_, blockSize)) {}
    CheckpointPlan(const CheckpointPlan&) = default;
    CheckpointPlan& operator=(const CheckpointPlan&) = default;
    ValuePlan valuePlan() const { return ValuePlan(plan_); }
    CheckpointWorkspace createWorkspace() const { return CheckpointWorkspace(plan_); }
    CheckpointHvpWorkspace createHvpWorkspace() const { return CheckpointHvpWorkspace(plan_); }
    std::uint64_t hvpWorkspaceBytes() const noexcept {
        return 2 * workspaceBytes() + plan_->pathBytes(true);
    }
    Index blockSize() const noexcept { return plan_->block; }
    Index blockCount() const noexcept { return plan_->blocks; }
    std::uint64_t workspaceBytes() const noexcept {
        return (static_cast<std::uint64_t>(plan_->blocks) * plan_->slots + plan_->block) * sizeof(double);
    }
    std::uint64_t mappingBytes() const noexcept { return plan_->mappingBytes(); }

    // Evaluate all outputs and their row-major Jacobian at one point.
    void jacobian(CheckpointWorkspace& w, const std::vector<double>& inputs,
                  std::vector<double>& values, std::vector<double>& matrix) const {
        if (w.plan_ != plan_) throw std::invalid_argument("Incompatible checkpoint workspace");
        const auto n = plan_->function.inputCount(), m = plan_->function.outputCount();
        if (n > matrix.max_size() / m) throw std::length_error("Jacobian exceeds vector capacity");
        if (inputs.size() != n || values.size() != m || matrix.size() != m*n ||
            &inputs == &values || &inputs == &matrix || &values == &matrix)
            throw std::invalid_argument("Invalid Jacobian buffers");
        for (double x : inputs) detail::inputValue(x);
        try {
            std::visit([&](const auto& slots) {
                row(w, slots, inputs.data(), values.data(), matrix.data(), nullptr, 0);
                if (!n) return;
                // The first pass captured all block boundaries. Later rows
                // reconstruct only the local values needed for each pullback.
                for (Index i = 1; i < m; ++i)
                    reverse(w, slots, inputs.data(), matrix.data()+i*n, nullptr, i, plan_->blocks == 1);
            }, plan_->mapping);
        } catch (...) {
            const auto nan = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), nan);
            std::fill(matrix.begin(), matrix.end(), nan);
            throw;
        }
    }

    // Reuse each row of the destination for a basis direction and then
    // its product. Transpose at the end to retain the computed orientation
    // even if mixed partials differ slightly in floating-point arithmetic.
    void hessian(CheckpointHvpWorkspace& w, const std::vector<double>& inputs,
                 std::vector<double>& matrix, Index output = 0) const {
        if (w.primal_.plan_ != plan_) throw std::invalid_argument("Incompatible checkpoint HVP workspace");
        if (output >= plan_->function.outputCount()) throw std::out_of_range("Output index");
        const auto n = plan_->function.inputCount();
        if (n && n > matrix.max_size() / n) throw std::length_error("Hessian exceeds vector capacity");
        if (inputs.size() != n || matrix.size() != n*n || &inputs == &matrix)
            throw std::invalid_argument("Invalid Hessian buffers");
        for (double x : inputs) detail::inputValue(x);
        try {
            std::visit([&](const auto& slots) {
                if (!n) {
                    // A constant function still needs a checked forward evaluation.
                    row(w.primal_, slots, nullptr, nullptr, nullptr, nullptr, output);
                    return;
                }
                for (Index col = 0; col < n; ++col) {
                    auto* basis = matrix.data() + col*n;
                    std::fill_n(basis, n, 0.0);
                    basis[col] = 1.0;
                    hvpRow(w, slots, inputs.data(), basis, nullptr, basis, output, col != 0);
                }
            }, plan_->mapping);
            for (Index i = 0; i < n; ++i)
                for (Index j = 0; j < i; ++j) std::swap(matrix[i*n+j], matrix[j*n+i]);
        } catch (...) {
            std::fill(matrix.begin(), matrix.end(), std::numeric_limits<double>::quiet_NaN());
            throw;
        }
    }

    double evaluateHvp(CheckpointHvpWorkspace& w, const std::vector<double>& inputs,
                       const std::vector<double>& direction, std::vector<double>& gradient,
                       std::vector<double>& product, Index output = 0) const {
        if (w.primal_.plan_ != plan_) throw std::invalid_argument("Incompatible checkpoint HVP workspace");
        const auto& f = plan_->function;
        if (output >= f.outputCount()) throw std::out_of_range("Output index");
        const auto n = f.inputCount();
        if (inputs.size() != n || direction.size() != n || gradient.size() != n || product.size() != n ||
            &gradient == &product || &inputs == &gradient || &inputs == &product ||
            &direction == &gradient || &direction == &product)
            throw std::invalid_argument("Invalid second-order buffers");
        for (double x : inputs) detail::inputValue(x);
        for (double x : direction) detail::inputValue(x);
        double value;
        runHvp(w, {{1, {inputs.data(), n}, {&value, 1}}, {direction.data(), n},
                   {gradient.data(), n}, {product.data(), n}, output});
        return value;
    }
    void evaluateBatchHvp(CheckpointHvpWorkspace& w, const std::vector<double>& inputs,
                          const std::vector<double>& directions, Index rows,
                          std::vector<double>& values, std::vector<double>& gradients,
                          std::vector<double>& products, Index output = 0) const {
        runHvp(w, detail::vectorHvp(inputs, directions, rows, values, gradients, products, output));
    }
    void evaluateBatchHvp(CheckpointHvpWorkspace& w, BatchView batch, ConstBufferView directions,
                          BufferView gradients, BufferView products, Index output = 0) const {
        runHvp(w, {batch, directions, gradients, products, output});
    }

    void evaluateBatch(CheckpointWorkspace& w, const std::vector<double>& inputs, Index rows,
                       std::vector<double>& values) const {
        run(w, detail::vectorBatch(inputs, rows, values, nullptr, 0));
    }
    void evaluateBatch(CheckpointWorkspace& w, BatchView batch) const {
        run(w, {batch, std::nullopt, 0});
    }
    void evaluateBatch(CheckpointWorkspace& w, const std::vector<double>& inputs, Index rows,
                       std::vector<double>& values, std::vector<double>& gradients,
                       Index output = 0) const {
        run(w, detail::vectorBatch(inputs, rows, values, &gradients, output));
    }
    void evaluateBatch(CheckpointWorkspace& w, BatchView batch, BufferView gradients,
                       Index output = 0) const {
        run(w, {batch, gradients, output});
    }
    void evaluateBatchVjp(CheckpointWorkspace& w, const std::vector<double>& inputs, Index rows,
                          std::vector<double>& values, const std::vector<double>& seeds,
                          std::vector<double>& gradients) const {
        run(w, detail::vectorBatch(inputs, rows, values, &gradients, 0, &seeds));
    }
    void evaluateBatchVjp(CheckpointWorkspace& w, BatchView batch, ConstBufferView seeds,
                          BufferView gradients) const {
        run(w, {batch, gradients, 0, seeds});
    }
};

} // namespace adjointforge
