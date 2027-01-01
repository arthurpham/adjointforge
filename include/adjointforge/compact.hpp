#pragma once

#include "batch.hpp"
#include <type_traits>
#include <variant>

namespace adjointforge {
namespace detail {
template<class Model, class Scratch, class Job> struct WorkerPool;

// A schedule is independent of the input data. The graph is still evaluated
// in recording order and is shared with the original Function.
struct ValueSchedule {
    Function function;
    Index slots = 0, branches = 0;
    bool needsPaths = false;
    using Map = std::variant<std::vector<std::uint8_t>, std::vector<std::uint16_t>,
                             std::vector<std::uint32_t>>;
    Map mapping;

    ValueSchedule(const Function& f, const Program& p) : function(f) {
        const Index count = p.nodes.size();
        // A byte for an earlier node tells us whether a later user or
        // output keeps it live. On reaching the node, replace that byte
        // with a mask of the operands that it reads for the last time.
        std::vector<std::uint8_t> uses(count);
        Index live = 0;
        auto retain = [&](Index id) {
            if (uses[id]) return false;
            uses[id] = 1;
            ++live;
            return true;
        };
        for (auto id : p.outputs) retain(id);
        slots = (std::max)(p.inputs, live);
        for (Index i = count; i-- > p.inputs;) {
            const auto& n = p.nodes[i];
            if (routesTangent(n)) ++branches;
            if (cancelsTangent(n) || n.op == Op::compare) needsPaths = true;
            --live; // Every non-input in a finalized graph is reachable.
            std::uint8_t mask = 0, bit = 1;
            Program::operands(n, [&](Index id) {
                if (retain(id)) mask |= bit; // Repeated arguments die once.
                bit = static_cast<std::uint8_t>(bit << 1);
            });
            uses[i] = mask;
            slots = (std::max)(slots, live);
        }

        // Read each mask before overwriting it. The one-byte layout can
        // reuse the allocation directly, even on a very long recording.
        const auto pack = [&](auto& slot, const auto& masks) {
            using Id = typename std::decay_t<decltype(slot)>::value_type;
            std::vector<Id> free;
            Index next = p.inputs;
            for (Index i = 0; i < p.inputs; ++i) {
                if (!masks[i]) free.push_back(static_cast<Id>(i));
                slot[i] = static_cast<Id>(i);
            }
            for (Index i = p.inputs; i < count; ++i) {
                const auto mask = masks[i];
                const auto& n = p.nodes[i];
                if (mask & 1u) free.push_back(slot[n.a]);
                if (mask & 2u) free.push_back(slot[n.b]);
                if (mask & 4u) free.push_back(slot[n.c]);
                if (free.empty()) slot[i] = static_cast<Id>(next++);
                else {
                    slot[i] = free.back();
                    free.pop_back();
                }
            }
        };
        if (slots <= 256) {
            auto& narrowMap = mapping.emplace<0>(std::move(uses));
            pack(narrowMap, narrowMap);
        } else if (slots <= 65536) {
            pack(mapping.emplace<1>(count), uses);
        } else {
            pack(mapping.emplace<2>(count), uses);
        }
    }

    static Index bytesForBits(Index n) noexcept { return n/8 + (n%8 != 0); }
    Index markBytes(bool selected) const noexcept {
        if (!branches && !needsPaths && !(selected && function.outputCount() > 1)) return 0;
        return bytesForBits(function.nodeCount());
    }
    Index pathBytes(bool selected = false) const noexcept {
        return markBytes(selected) + bytesForBits(branches);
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
    // Keep ordinary arithmetic in the replay loop. Only the general
    // rules need ternary operands, activity flags or callback dispatch.
    if (n.op == Op::mul) return checked(a * read[n.b]);
    if (n.op == Op::add) return checked(a + read[n.b]);
    if (n.op == Op::sub) return checked(a - read[n.b]);
    if (n.op == Op::unary && n.unary == Unary::neg) return -a;
    const auto b = n.op == Op::unary ? 0.0 : read[n.b];
    const auto c = n.ternary() ? read[n.c] : 0.0;
    const bool activeExponent = n.op == Op::binary && p.nodes[n.b].active;
    return checked(compute(n, a, b, c, activeExponent));
}

template<class Slots>
struct LiveValues {
    const Slots& slot;
    const double* data;
    double operator[](Index i) const { return data[slot[i]]; }
};

// One bit per node marks the derivative paths. Only operations with a
// data-dependent choice need a second bit, packed in recording order.
class CompactPaths {
    std::vector<std::uint8_t> bits_;
    Index offset_;

    void mark(Index i) noexcept {
        bits_[i/8] |= static_cast<std::uint8_t>(1u << (i%8));
    }
public:
    explicit CompactPaths(const ValueSchedule& plan, bool selected = false)
        : bits_(plan.pathBytes(selected)), offset_(plan.markBytes(selected)) {}
    bool needed(Index i) const noexcept {
        return bits_.empty() || (bits_[i/8] & (1u << (i%8))) != 0;
    }

    template<class Slots>
    void prepare(const Program& p, const Slots& slot, double* v, const Index* selected = nullptr) {
        if (bits_.empty()) return;
        std::fill(bits_.begin(), bits_.end(), 0);
        Index branch = 0;
        if (offset_ != bits_.size()) {
            const LiveValues<Slots> read{slot, v};
            for (Index i = p.inputs; i < p.nodes.size(); ++i) {
                const auto& n = p.nodes[i];
                if (routesTangent(n)) {
                    if (firstBranch(n, read))
                        bits_[offset_ + branch/8] |= static_cast<std::uint8_t>(1u << (branch%8));
                    ++branch;
                }
                v[slot[i]] = scheduledValue(p, i, read);
            }
        }
        if (selected) mark(*selected);
        else for (Index output : p.outputs) mark(output);
        for (Index i = p.nodes.size(); i-- > p.inputs;) {
            const auto& n = p.nodes[i];
            if (routesTangent(n)) --branch; // also consume choices on unmarked paths
            if (!needed(i)) continue;
            tangentParents(n, [&] {
                return (bits_[offset_ + branch/8] & (1u << (branch%8))) != 0;
            }, [&](Index id) { mark(id); });
        }
    }
};

} // namespace detail

class CompactJvpWorkspace {
    friend class ValuePlan;
    std::shared_ptr<const detail::ValueSchedule> schedule_;
    std::vector<double> values_, tangents_;
    detail::CompactPaths paths_;

    explicit CompactJvpWorkspace(std::shared_ptr<const detail::ValueSchedule> schedule)
        : schedule_(std::move(schedule)), values_(schedule_->slots), tangents_(schedule_->slots),
          paths_(*schedule_) {}
public:
    CompactJvpWorkspace(CompactJvpWorkspace&&) noexcept = default;
    CompactJvpWorkspace& operator=(CompactJvpWorkspace&&) noexcept = default;
};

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

// Primal and directional replay with last-use slot reuse. The mapping is shared across
// copies of the plan. Each evaluation stream needs a distinct workspace.
class ValuePlan {
    friend class CheckpointPlan;
    friend struct detail::WorkerPool<ValuePlan, ValueWorkspace, detail::BatchRequest>;
    friend struct detail::WorkerPool<ValuePlan, CompactJvpWorkspace, detail::JvpRequest>;
    explicit ValuePlan(std::shared_ptr<const detail::ValueSchedule> schedule)
        : schedule_(std::move(schedule)) {}

    using Index = detail::Index;
    std::shared_ptr<const detail::ValueSchedule> schedule_;

    template<class Slots>
    static void replay(const detail::Program& p, double* v, const Slots& slot,
                       const double* inputs, double* outputs) {
        for (Index j = 0; j < p.inputs; ++j) v[j] = detail::inputValue(inputs[j]);
        const detail::LiveValues<Slots> read{slot, v};
        for (Index i = p.inputs; i < p.nodes.size(); ++i)
            v[slot[i]] = detail::scheduledValue(p, i, read);
        for (Index k = 0; k < p.outputs.size(); ++k) outputs[k] = v[slot[p.outputs[k]]];
    }

    template<class Slots>
    static void directional(const detail::Program& p, CompactJvpWorkspace& w, const Slots& slot,
                            const double* inputs, const double* directions,
                            double* outputs, double* tangents) {
        auto& v = w.values_;
        auto& d = w.tangents_;
        for (Index j = 0; j < p.inputs; ++j) v[j] = detail::inputValue(inputs[j]);
        const detail::LiveValues<Slots> values{slot, v.data()}, deltas{slot, d.data()};
        w.paths_.prepare(p, slot, v.data());
        try {
            for (Index j = 0; j < p.inputs; ++j) {
                v[j] = inputs[j]; // the optional path sweep can recycle input slots
                d[j] = detail::inputValue(directions[j]);
            }
            for (Index i = p.inputs; i < p.nodes.size(); ++i) {
                const double value = detail::scheduledValue(p, i, values);
                // The result slot may still hold any one of the operands.
                const double delta = p.nodes[i].active && w.paths_.needed(i)
                    ? detail::checked(detail::tangentNode(p, i, values, deltas, value)) : 0.0;
                v[slot[i]] = value;
                d[slot[i]] = delta;
            }
        } catch (...) {
            // Ordinary replay validates the complete primal before the
            // direction. Preserve this failure order on the rare error path.
            if (!w.schedule_->branches) replay(p, v.data(), slot, inputs, outputs);
            throw;
        }
        for (Index k = 0; k < p.outputs.size(); ++k) {
            outputs[k] = values[p.outputs[k]];
            tangents[k] = deltas[p.outputs[k]];
        }
    }

    static constexpr Index width() noexcept { return 1; }

    void validate(const CompactJvpWorkspace& w, const detail::JvpRequest& job) const {
        if (w.schedule_ != schedule_) throw std::invalid_argument("Incompatible compact JVP workspace");
        detail::validateDirectional(schedule_->function, job.batch, job.directions, job.tangents);
    }
    void evaluateRange(CompactJvpWorkspace& w, const detail::JvpRequest& job,
                       Index row, Index end) const {
        const auto& f = schedule_->function;
        const auto& batch = job.batch;
        const auto n = f.inputCount(), m = f.outputCount();
        try {
            std::visit([&](const auto& slot) {
                for (; row < end; ++row)
                    directional(*f.program_, w, slot,
                                n ? batch.inputs.data + row*n : nullptr,
                                n ? job.directions.data + row*n : nullptr,
                                batch.values.data + row*m, job.tangents.data + row*m);
            }, schedule_->mapping);
        } catch (...) {
            const double missing = std::numeric_limits<double>::quiet_NaN();
            const auto remaining = (end - row) * m;
            std::fill_n(batch.values.data + row*m, remaining, missing);
            std::fill_n(job.tangents.data + row*m, remaining, missing);
            throw;
        }
    }

    void validate(const ValueWorkspace& w, const detail::BatchRequest& job) const {
        if (w.schedule_ != schedule_) throw std::invalid_argument("Incompatible value workspace");
        if (job.gradients) throw std::invalid_argument("Value-only workspace");
        detail::validateBuffers(schedule_->function, job);
    }
    void evaluateRange(ValueWorkspace& w, const detail::BatchRequest& job,
                       Index row, Index end) const {
        valuesRange(w.values_, job, row, end);
    }
    void valuesRange(std::vector<double>& scratch, const detail::BatchRequest& job,
                     Index row, Index end) const {
        const auto& f = schedule_->function;
        const auto& batch = job.batch;
        try {
            std::visit([&](const auto& slot) {
                for (; row < end; ++row) {
                    const auto* inputs = f.inputCount() ? batch.inputs.data + row * f.inputCount() : nullptr;
                    replay(*f.program_, scratch.data(), slot, inputs,
                           batch.values.data + row * f.outputCount());
                }
            }, schedule_->mapping);
        } catch (...) {
            detail::invalidateRows(f, row, end, job);
            throw;
        }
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

    CompactJvpWorkspace createJvpWorkspace() const { return CompactJvpWorkspace(schedule_); }
    std::uint64_t jvpWorkspaceBytes() const noexcept {
        return 2 * workspaceBytes() + schedule_->pathBytes();
    }

    void evaluateJvp(CompactJvpWorkspace& w, const std::vector<double>& inputs,
                     const std::vector<double>& directions, std::vector<double>& values,
                     std::vector<double>& tangents) const {
        evaluateBatchJvp(w, inputs, directions, 1, values, tangents);
    }
    void evaluateBatchJvp(CompactJvpWorkspace& w, const std::vector<double>& inputs,
                          const std::vector<double>& directions, Index rows,
                          std::vector<double>& values, std::vector<double>& tangents) const {
        evaluateBatchJvp(w, detail::directionalBatch(inputs, directions, rows, values, tangents),
                         {directions.data(), directions.size()}, {tangents.data(), tangents.size()});
    }
    void evaluateBatchJvp(CompactJvpWorkspace& w, BatchView batch,
                          ConstBufferView directions, BufferView tangents) const {
        const detail::JvpRequest job{batch, directions, tangents};
        validate(w, job);
        evaluateRange(w, job, 0, batch.rows);
    }

    void evaluate(ValueWorkspace& w, const std::vector<double>& inputs,
                  std::vector<double>& outputs) const {
        evaluateBatch(w, inputs, 1, outputs);
    }
    void evaluateBatch(ValueWorkspace& w, const std::vector<double>& inputs,
                       Index rows, std::vector<double>& outputs) const {
        evaluateBatch(w, detail::vectorBatch(inputs, rows, outputs, nullptr, 0).batch);
    }
    void evaluateBatch(ValueWorkspace& w, BatchView batch) const {
        const detail::BatchRequest job{batch, std::nullopt, 0};
        validate(w, job);
        evaluateRange(w, job, 0, batch.rows);
    }
};

} // namespace adjointforge
