#pragma once

#include "compact.hpp"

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
    std::shared_ptr<const detail::CheckpointSchedule> plan_;
    std::vector<double> live_, saved_, local_;

    explicit CheckpointWorkspace(std::shared_ptr<const detail::CheckpointSchedule> plan)
        : plan_(std::move(plan)), live_(plan_->slots),
          saved_((plan_->blocks - 1) * plan_->slots), local_(plan_->block) {}
public:
    CheckpointWorkspace(CheckpointWorkspace&&) noexcept = default;
    CheckpointWorkspace& operator=(CheckpointWorkspace&&) noexcept = default;
};

// Gradient and vector-Jacobian product replay with bounded block storage.
class CheckpointPlan {
    using Index = detail::Index;
    std::shared_ptr<const detail::CheckpointSchedule> plan_;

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
    void row(CheckpointWorkspace& w, const Slots& slot, const double* inputs, double* values,
             double* gradient, const double* seeds, Index output) const {
        const auto& p = *plan_->function.program_;
        auto& live = w.live_;
        for (Index j = 0; j < p.inputs; ++j) live[j] = detail::inputValue(inputs[j]);
        const auto block = [&](Index k) {
            const Index begin = p.inputs + k * plan_->block;
            const auto* prior = k ? w.saved_.data() + (k - 1) * plan_->slots : inputs;
            return Block<Slots>{slot, prior, w.local_.data(), begin,
                                begin + (std::min)(plan_->block, p.nodes.size() - begin)};
        };
        for (Index k = 0; k < plan_->blocks; ++k) {
            const auto part = block(k);
            part.forward(p);
            for (Index i = part.begin; i < part.end; ++i) live[slot[i]] = part[i];
            if (k + 1 < plan_->blocks)
                std::copy_n(live.data(), live.size(), w.saved_.data() + k * live.size());
        }
        for (Index j = 0; j < p.outputs.size(); ++j) values[j] = live[slot[p.outputs[j]]];

        // Reuse the same slots for adjoints in reverse lifetime order.
        std::fill(live.begin(), live.end(), 0.0);
        if (seeds) {
            for (Index j = 0; j < p.outputs.size(); ++j) {
                auto& dest = live[slot[p.outputs[j]]];
                dest = detail::checked(dest + detail::inputValue(seeds[j]));
            }
        } else {
            live[slot[p.outputs[output]]] = 1.0;
        }
        const auto add = [&](Index id, double delta) {
            if (!p.nodes[id].active) return;
            auto& dest = live[slot[id]];
            dest = detail::checked(dest + delta);
        };
        for (Index k = plan_->blocks; k-- > 0;) {
            const auto part = block(k);
            if (k + 1 < plan_->blocks) part.forward(p); // last block is still resident
            for (Index i = part.end; i-- > part.begin;) {
                const double seed = live[slot[i]];
                // A last-use operand may have donated this very slot.
                live[slot[i]] = 0.0;
                if (seed != 0.0 && p.nodes[i].active)
                    detail::pullback(p.nodes, i, part, seed, add);
            }
        }
        if (p.inputs) std::copy_n(live.data(), p.inputs, gradient);
    }

    void run(CheckpointWorkspace& w, const detail::BatchRequest& job) const {
        if (w.plan_ != plan_) throw std::invalid_argument("Incompatible checkpoint workspace");
        const auto& f = plan_->function;
        detail::validateBuffers(f, job);
        const auto n = f.inputCount(), m = f.outputCount();
        Index r = 0;
        try {
            std::visit([&](const auto& slots) {
                for (; r < job.batch.rows; ++r)
                    row(w, slots, n ? job.batch.inputs.data + r*n : nullptr,
                        job.batch.values.data + r*m, n ? job.gradients->data + r*n : nullptr,
                        job.seeds ? job.seeds->data + r*m : nullptr, job.output);
            }, plan_->mapping);
        } catch (...) {
            detail::invalidateRows(f, r, job.batch.rows, job);
            throw;
        }
    }

public:
    // Zero selects an automatic block size. Inputs are never recomputed.
    explicit CheckpointPlan(const Function& f, Index blockSize = 0)
        : plan_(std::make_shared<const detail::CheckpointSchedule>(f, *f.program_, blockSize)) {}
    CheckpointPlan(const CheckpointPlan&) = default;
    CheckpointPlan& operator=(const CheckpointPlan&) = default;
    CheckpointWorkspace createWorkspace() const { return CheckpointWorkspace(plan_); }
    Index blockSize() const noexcept { return plan_->block; }
    Index blockCount() const noexcept { return plan_->blocks; }
    std::uint64_t workspaceBytes() const noexcept {
        return (static_cast<std::uint64_t>(plan_->blocks) * plan_->slots + plan_->block) * sizeof(double);
    }
    std::uint64_t mappingBytes() const noexcept { return plan_->mappingBytes(); }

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
