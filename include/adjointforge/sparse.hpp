#pragma once

#include "checkpoint.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace adjointforge {
namespace detail {

struct FullSparseState;
struct CheckpointSparseState;

// Temporary dependency storage shared by all rows during planning.
struct SparseDependencies {
    using Stamp = std::uint16_t;
    const Program& p;
    std::vector<Stamp> marks;
    std::vector<Slot> pending, guards;
    Stamp epoch = 0;
    bool masks;

    explicit SparseDependencies(const Program& program)
        : p(program), marks(p.nodes.size()), masks(buildMasks()) {}

    // For narrow inputs, propagate the entire pattern in one forward
    // pass. Passive choices can require extra control conflicts, so use
    // the general traversal in that case.
    bool buildMasks() {
        if (p.inputs > std::numeric_limits<Stamp>::digits || p.outputs.size() < 2) return false;
        for (Index i = 0; i < p.inputs; ++i) marks[i] = static_cast<Stamp>(1u << i);
        for (Index i = p.inputs; i < p.nodes.size(); ++i) {
            const auto& n = p.nodes[i];
            if (!n.active || n.op == Op::compare) continue;
            if (n.op == Op::choose) {
                if (!p.nodes[n.b].active && !p.nodes[n.c].active) {
                    std::fill(marks.begin(), marks.end(), 0);
                    return false;
                }
                marks[i] = static_cast<Stamp>(marks[n.b] | marks[n.c]);
            } else {
                Stamp mask = marks[n.a];
                if (n.op != Op::unary) mask |= marks[n.b];
                if (n.op == Op::fused) mask |= marks[n.c];
                marks[i] = mask;
            }
        }
        return true;
    }

    template<class Emit>
    void collect(Index output, Emit emit) {
        if (masks) {
            for (Index i = 0; i < p.inputs; ++i)
                if (marks[output] & (1u << i)) emit(i);
            return;
        }

        // Reuse the two-byte table for row stamps. Reserve zero for
        // unseen nodes and clear the table only when the stamp wraps.
        if (++epoch == 0) {
            std::fill(marks.begin(), marks.end(), 0);
            ++epoch;
        }
        guards.clear();
        // Emit inputs immediately. Follow one computed parent directly
        // and put only its siblings on the work stack.
        const Index none = p.nodes.size();
        Index current = none, remaining = p.inputs;
        const auto visit = [&](Index id) {
            if (!p.nodes[id].active || marks[id] == epoch) return;
            marks[id] = epoch;
            if (id < p.inputs) {
                emit(id);
                --remaining;
            } else {
                if (current != none) pending.push_back(current);
                current = id;
            }
        };
        visit(output);
        while (current != none || !pending.empty()) {
            if (current == none) {
                current = pending.back();
                pending.pop_back();
            }
            const Index id = current;
            current = none;
            const auto& n = p.nodes[id];
            if (n.op == Op::choose) {
                // The predicate selects an arm but has no derivative.
                visit(n.b);
                visit(n.c);
                // Even with no input columns, a shared choice can feed
                // a singular derivative. Keep such seeds separate.
                if (id != output && !p.nodes[n.b].active && !p.nodes[n.c].active)
                    guards.push_back(id);
            } else if (n.op != Op::compare && n.op != Op::constant) {
                visit(n.a);
                if (n.op != Op::unary) visit(n.b);
                if (n.op == Op::fused) visit(n.c);
            }
            // Only a lone output is free from inter-row conflicts.
            if (p.outputs.size() == 1 && remaining == 0) break;
        }
    }
};

struct SparseSchedule {
    Function function;
    std::vector<Index> offsets, columns;
    // Linked lists of output rows, one list per reverse sweep.
    std::vector<Index> first, next;

    // Colors already taken by one input. Compress the initial consecutive
    // run so even a column shared by every row needs no conflict matrix.
    struct Used {
        Index prefix = 0;
        std::vector<Index> extra; // descending, all strictly above prefix

        void insert(Index color) {
            if (color == prefix) {
                ++prefix;
                while (!extra.empty() && extra.back() == prefix) {
                    extra.pop_back();
                    ++prefix;
                }
            } else {
                const auto pos = std::lower_bound(extra.begin(), extra.end(), color,
                                                  std::greater<Index>{});
                extra.insert(pos, color);
            }
        }
    };

    SparseSchedule(const Function& f, const Program& p) : function(f) {
        const Index rows = p.outputs.size();
        const Index capacity = (std::min)(std::vector<double>().max_size(),
            static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(double));
        if (rows >= offsets.max_size() || rows > capacity || p.nodes.size() > capacity)
            throw std::length_error("Sparse Jacobian dimensions exceed capacity");
        offsets.reserve(rows + 1);
        offsets.push_back(0);
        next.assign(rows, rows);

        SparseDependencies dependencies(p);
        std::vector<Index> blocked(rows, rows);
        std::vector<Used> used(p.inputs);
        std::unordered_map<Index, Used> control;
        const auto& guards = dependencies.guards;
        for (Index row = 0; row < rows; ++row) {
            const Index begin = columns.size();
            dependencies.collect(p.outputs[row], [&](Index id) {
                if (columns.size() >= capacity || columns.size() == columns.max_size())
                    throw std::length_error("Sparse Jacobian entries exceed capacity");
                columns.push_back(id);
            });
            offsets.push_back(columns.size());
            if (begin == columns.size() && guards.empty()) continue;
            if (!dependencies.masks)
                std::sort(columns.begin() + static_cast<std::ptrdiff_t>(begin), columns.end());

            // First-fit coloring in declaration order. The extra control
            // conflict never creates a numerical entry in the CSR pattern.
            const auto each = [&](auto apply) {
                for (Index k = begin; k < columns.size(); ++k) apply(used[columns[k]]);
                for (Index id : guards) apply(control[id]);
            };
            Index color = 0;
            each([&](const Used& colors) {
                color = (std::max)(color, colors.prefix);
                for (Index c : colors.extra) blocked[c] = row;
            });
            while (color < first.size() && blocked[color] == row) ++color;
            if (color == first.size()) first.push_back(rows);
            each([&](Used& colors) { colors.insert(color); });
            next[row] = first[color];
            first[color] = row;
        }
    }
};

} // namespace detail

class SparseJacobianWorkspace {
    friend class SparseJacobian;
    std::shared_ptr<const detail::SparseSchedule> plan_;
    Workspace scalar_;

    explicit SparseJacobianWorkspace(std::shared_ptr<const detail::SparseSchedule> plan)
        : plan_(std::move(plan)), scalar_(plan_->function.createWorkspace()) {}
public:
    SparseJacobianWorkspace(SparseJacobianWorkspace&&) noexcept = default;
    SparseJacobianWorkspace& operator=(SparseJacobianWorkspace&&) noexcept = default;
};

// Fixed zero-based CSR pattern. Each color groups structurally disjoint
// rows so a single weighted reverse sweep recovers all their entries.
class SparseJacobian {
    friend struct detail::FullSparseState;
    friend struct detail::CheckpointSparseState;
    using Buffer = std::vector<double>;
    using Index = detail::Index;
    std::shared_ptr<const detail::SparseSchedule> plan_;

    template<class Location, class Pullback>
    void colors(Buffer& adjoints, Buffer& entries, Index begin, Index end,
                Location location, Pullback pullback) const {
        const auto& p = *plan_;
        const auto& outputs = p.function.program_->outputs;
        const Index rows = outputs.size();
        for (Index color = begin; color < end; ++color) {
            const Index first = p.first[color];
            // Seed only this color's output nodes. Accumulate repeated
            // slots just as in a weighted reverse pass with unit seeds.
            std::fill(adjoints.begin(), adjoints.end(), 0.0);
            Index stop = 0;
            for (Index i = first; i != rows; i = p.next[i]) {
                adjoints[location(outputs[i])] += 1.0;
                stop = (std::max)(stop, outputs[i] + 1);
            }
            pullback(color, stop);
            // Both storage modes assign input j to slot j.
            for (Index i = first; i != rows; i = p.next[i]) {
                for (Index k = p.offsets[i]; k < p.offsets[i+1]; ++k)
                    entries[k] = adjoints[p.columns[k]];
            }
        }
    }

    void reverseRange(const Buffer& primal, Buffer& adjoints, Buffer& entries,
                      Index begin, Index end) const {
        colors(adjoints, entries, begin, end, [](Index i) { return i; },
               [&](Index, Index stop) { plan_->function.propagate(primal, adjoints, stop); });
    }

    void checkpointRange(const CheckpointPlan& compact, const CheckpointWorkspace& w,
                         const double* inputs, Buffer& live, double* local, Buffer& entries,
                         Index begin, Index end) const {
        std::visit([&](const auto& slots) {
            colors(live, entries, begin, end, [&](Index i) { return slots[i]; }, [&](Index color, Index stop) {
                // With one block, the caller's primal buffer stays read-only
                // for every sweep. Otherwise only color zero can start there.
                compact.propagate<true>(w, slots, inputs, live, local,
                                        compact.blockCount() == 1 || color == 0,
                                        stop);
            });
        }, compact.plan_->mapping);
    }

    template<class Action>
    void checkedReplay(const Buffer& inputs, Buffer& values, Buffer& entries, Action action) const {
        const auto& f = plan_->function;
        if (&inputs == &values || &inputs == &entries || &values == &entries ||
            inputs.size() != f.inputCount() || values.size() != f.outputCount() ||
            entries.size() != nonzeros())
            throw std::invalid_argument("Invalid sparse Jacobian buffers");
        try {
            action();
        } catch (...) {
            const auto missing = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), missing);
            std::fill(entries.begin(), entries.end(), missing);
            throw;
        }
    }

    template<class Reverse>
    void replay(SparseJacobianWorkspace& w, const Buffer& inputs,
                Buffer& values, Buffer& entries, Reverse reverse) const {
        const auto& f = plan_->function;
        if (w.plan_ != plan_) throw std::invalid_argument("Incompatible sparse Jacobian workspace");
        checkedReplay(inputs, values, entries, [&] {
            w.scalar_.setInputs(inputs);
            f.forward(w.scalar_);
            try {
                reverse(w.scalar_.values_, w.scalar_.adjoints_);
            } catch (...) {
                // Coloring changes the order in which errors surface.
                // Recover the dense Jacobian's first failing output.
                for (Index i = 0; i < values.size(); ++i) f.reverse(w.scalar_, i);
                throw;
            }
            for (Index i = 0; i < values.size(); ++i) values[i] = w.scalar_.value(i);
        });
    }

    void requireCompatible(const CheckpointPlan& compact) const {
        if (!compact.plan_ || compact.plan_->function.program_ != plan_->function.program_)
            throw std::invalid_argument("Incompatible checkpointed sparse Jacobian");
    }

    template<class Reverse>
    void replay(const CheckpointPlan& compact, CheckpointWorkspace& w, const Buffer& inputs,
                Buffer& values, Buffer& entries, Reverse reverse) const {
        requireCompatible(compact);
        checkedReplay(inputs, values, entries, [&] {
            std::visit([&](const auto& slots) {
                compact.forward(w, slots, inputs.data(), values.data());
                try {
                    reverse(w.live_, w.local_.data());
                } catch (...) {
                    for (Index i = 0; i < values.size(); ++i)
                        compact.reverse(w, slots, inputs.data(), nullptr, nullptr, i,
                                        compact.blockCount() == 1);
                    throw;
                }
            }, compact.plan_->mapping);
        });
    }

public:
    explicit SparseJacobian(const Function& f)
        : plan_(std::make_shared<const detail::SparseSchedule>(f, *f.program_)) {}
    SparseJacobian(const SparseJacobian&) = default;
    SparseJacobian& operator=(const SparseJacobian&) = default;

    const std::vector<Index>& rowOffsets() const noexcept { return plan_->offsets; }
    const std::vector<Index>& columnIndices() const noexcept { return plan_->columns; }
    Index nonzeros() const noexcept { return plan_->columns.size(); }
    Index sweeps() const noexcept { return plan_->first.size(); }
    std::uint64_t workspaceBytes() const noexcept {
        return plan_->function.workspaceBytes();
    }
    SparseJacobianWorkspace createWorkspace() const { return SparseJacobianWorkspace(plan_); }

    // Use any checkpoint workspace for this exact function. The CSR
    // pattern and coloring do not depend on the block size.
    void evaluate(CheckpointWorkspace& w, const std::vector<double>& inputs,
                  std::vector<double>& values, std::vector<double>& entries) const {
        const CheckpointPlan compact(w.plan_);
        replay(compact, w, inputs, values, entries, [&](Buffer& live, double* local) {
            checkpointRange(compact, w, inputs.data(), live, local, entries, 0, sweeps());
        });
    }

    void evaluate(SparseJacobianWorkspace& w, const std::vector<double>& inputs,
                  std::vector<double>& values, std::vector<double>& entries) const {
        replay(w, inputs, values, entries, [&](const auto& primal, auto& adjoints) {
            reverseRange(primal, adjoints, entries, 0, sweeps());
        });
    }
};

} // namespace adjointforge
