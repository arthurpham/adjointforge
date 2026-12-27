#pragma once

#include "batch.hpp"
#include <type_traits>
#include <variant>

namespace adjointforge {
namespace detail {

// A schedule is independent of the input data. The graph is still evaluated
// in recording order and is shared with the original Function.
struct ValueSchedule {
    Function function;
    Index slots = 0;
    using Map = std::variant<std::vector<std::uint8_t>, std::vector<std::uint16_t>,
                             std::vector<std::uint32_t>>;
    Map mapping;

    ValueSchedule(const Function& f, const Program& p) : function(f) {
        const Index count = p.nodes.size();
        // Program slot IDs are checked 32-bit quantities. A last use of
        // count pins an output until all reported values have been copied.
        std::vector<std::uint32_t> last(count), slot(count), free;
        auto operands = [](const Node& n, auto visit) {
            if (n.op == Op::constant) return;
            visit(n.a);
            if (n.op != Op::unary) visit(n.b);
            if (n.ternary()) visit(n.c);
        };
        for (Index i = p.inputs; i < count; ++i) {
            operands(p.nodes[i], [&](Index id) { last[id] = static_cast<std::uint32_t>(i); });
        }
        for (auto id : p.outputs) last[id] = static_cast<std::uint32_t>(count);
        slots = p.inputs;
        for (Index i = 0; i < p.inputs; ++i) {
            slot[i] = static_cast<std::uint32_t>(i);
            if (!last[i]) free.push_back(slot[i]);
        }
        for (Index i = p.inputs; i < count; ++i) {
            // Operands are read before the result is written, so a last
            // use can donate its slot to the result of this operation.
            operands(p.nodes[i], [&](Index id) {
                if (last[id] == i) {
                    free.push_back(slot[id]);
                    last[id] = 0; // release a repeated operand only once
                }
            });
            if (free.empty()) {
                slot[i] = static_cast<std::uint32_t>(slots++);
            } else {
                slot[i] = free.back();
                free.pop_back();
            }
        }
        // Each slot ID is strictly below slots. Narrow only after the
        // live-slot count proves the selected representation can hold it.
        const auto pack = [&](auto& entries) {
            using Slot = typename std::decay_t<decltype(entries)>::value_type;
            entries.reserve(count);
            for (auto id : slot) entries.push_back(static_cast<Slot>(id));
        };
        if (slots <= 256) pack(mapping.emplace<0>());
        else if (slots <= 65536) pack(mapping.emplace<1>());
        else mapping.emplace<2>(std::move(slot));
    }

    std::uint64_t mappingBytes() const noexcept {
        return std::visit([](const auto& indices) {
            return static_cast<std::uint64_t>(indices.size()) * sizeof(indices[0]);
        }, mapping);
    }
};

// Both compact forward replay and checkpoint reconstruction use these rules.
template<class Read>
inline double scheduledValue(const Program& p, Index i, const Read& read) {
    const auto& n = p.nodes[i];
    if (n.op == Op::constant) return n.literal;
    const auto a = read[n.a];
    const auto b = n.op == Op::unary ? 0.0 : read[n.b];
    const auto c = n.ternary() ? read[n.c] : 0.0;
    const bool activeExponent = n.op == Op::binary && p.nodes[n.b].active;
    return checked(compute(n, a, b, c, activeExponent));
}

} // namespace detail

class ValueWorkspace {
    friend class ValuePlan;
    std::shared_ptr<const detail::ValueSchedule> schedule_;
    std::vector<double> values_;

    explicit ValueWorkspace(std::shared_ptr<const detail::ValueSchedule> schedule)
        : schedule_(std::move(schedule)), values_(schedule_->slots) {}
public:
    ValueWorkspace(ValueWorkspace&&) noexcept = default;
    ValueWorkspace& operator=(ValueWorkspace&&) noexcept = default;
};

// Value-only replay with last-use slot reuse. The mapping is shared across
// copies of the plan. Each evaluation stream needs a distinct workspace.
class ValuePlan {
    using Index = detail::Index;
    std::shared_ptr<const detail::ValueSchedule> schedule_;

    template<class Slots>
    static void replay(const detail::Program& p, double* v, const Slots& slot,
                       const double* inputs, double* outputs) {
        for (Index j = 0; j < p.inputs; ++j) v[j] = detail::inputValue(inputs[j]);
        struct Read {
            const Slots& indices;
            const double* data;
            double operator[](Index i) const { return data[indices[i]]; }
        };
        const Read read{slot, v};
        for (Index i = p.inputs; i < p.nodes.size(); ++i)
            v[slot[i]] = detail::scheduledValue(p, i, read);
        for (Index k = 0; k < p.outputs.size(); ++k) outputs[k] = v[slot[p.outputs[k]]];
    }

public:
    explicit ValuePlan(const Function& f)
        : schedule_(std::make_shared<const detail::ValueSchedule>(f, *f.program_)) {}
    ValuePlan(const ValuePlan&) = default;
    ValuePlan& operator=(const ValuePlan&) = default;

    ValueWorkspace createWorkspace() const { return ValueWorkspace(schedule_); }
    std::uint64_t workspaceBytes() const noexcept {
        return static_cast<std::uint64_t>(schedule_->slots) * sizeof(double);
    }
    std::uint64_t mappingBytes() const noexcept { return schedule_->mappingBytes(); }

    void evaluate(ValueWorkspace& w, const std::vector<double>& inputs,
                  std::vector<double>& outputs) const {
        evaluateBatch(w, inputs, 1, outputs);
    }
    void evaluateBatch(ValueWorkspace& w, const std::vector<double>& inputs,
                       Index rows, std::vector<double>& outputs) const {
        evaluateBatch(w, detail::vectorBatch(inputs, rows, outputs, nullptr, 0).batch);
    }
    void evaluateBatch(ValueWorkspace& w, BatchView batch) const {
        if (w.schedule_ != schedule_) throw std::invalid_argument("Incompatible value workspace");
        const auto& f = schedule_->function;
        const detail::BatchRequest job{batch, std::nullopt, 0};
        detail::validateBuffers(f, job);
        Index row = 0;
        try {
            std::visit([&](const auto& slot) {
                for (; row < batch.rows; ++row) {
                    const auto* inputs = f.inputCount() ? batch.inputs.data + row * f.inputCount() : nullptr;
                    replay(*f.program_, w.values_.data(), slot, inputs,
                           batch.values.data + row * f.outputCount());
                }
            }, schedule_->mapping);
        } catch (...) {
            detail::invalidateRows(f, row, batch.rows, job);
            throw;
        }
    }
};

} // namespace adjointforge
