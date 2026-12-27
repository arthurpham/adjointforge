#pragma once

#include "adjointforge.hpp"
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

struct ParallelSparseState;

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

        // Visit only ancestors of each output. A row stamp avoids clearing
        // a graph-sized visited array for every output of a diagonal model.
        std::vector<Index> visited(p.nodes.size(), rows), pending, blocked(rows, rows);
        std::vector<Used> used(p.inputs);
        std::unordered_map<Index, Used> control;
        std::vector<Index> guards;
        for (Index row = 0; row < rows; ++row) {
            const auto visit = [&](Index id) {
                if (p.nodes[id].active && visited[id] != row) {
                    visited[id] = row;
                    pending.push_back(id);
                }
            };
            guards.clear();
            visit(p.outputs[row]);
            while (!pending.empty()) {
                const Index id = pending.back();
                pending.pop_back();
                const auto& node = p.nodes[id];
                if (node.op == Op::input) {
                    if (columns.size() >= capacity || columns.size() == columns.max_size())
                        throw std::length_error("Sparse Jacobian entries exceed capacity");
                    columns.push_back(id);
                } else if (node.op == Op::choose) {
                    // The predicate selects an arm but has no derivative.
                    visit(node.b);
                    visit(node.c);
                    // A choice of two passive arms can still be active due
                    // to the predicate. Downstream derivatives (e.g. sqrt)
                    // can be singular even with no input columns. Keep such
                    // paths separate so their seeds cannot cancel or combine.
                    if (id != p.outputs[row] && !p.nodes[node.b].active && !p.nodes[node.c].active)
                        guards.push_back(id);
                } else if (node.op != Op::compare && node.op != Op::constant) {
                    visit(node.a);
                    if (node.op != Op::unary) visit(node.b);
                    if (node.op == Op::fused) visit(node.c);
                }
            }
            const Index begin = offsets.back();
            offsets.push_back(columns.size());
            if (begin == columns.size() && guards.empty()) continue;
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
    friend struct detail::ParallelSparseState;
    using Index = detail::Index;
    std::shared_ptr<const detail::SparseSchedule> plan_;

    void reverseRange(const std::vector<double>& primal, std::vector<double>& adjoints,
                      std::vector<double>& entries, Index begin, Index end) const {
        const auto& p = *plan_;
        const auto& outputs = p.function.program_->outputs;
        const Index rows = outputs.size();
        for (Index color = begin; color < end; ++color) {
            const Index first = p.first[color];
            // Seed only this color's output nodes. Accumulate repeated
            // slots just as in a weighted reverse pass with unit seeds.
            std::fill(adjoints.begin(), adjoints.end(), 0.0);
            for (Index i = first; i != rows; i = p.next[i]) adjoints[outputs[i]] += 1.0;
            p.function.propagate(primal, adjoints);
            for (Index i = first; i != rows; i = p.next[i]) {
                for (Index k = p.offsets[i]; k < p.offsets[i+1]; ++k)
                    entries[k] = adjoints[p.columns[k]];
            }
        }
    }

    template<class Reverse>
    void replay(SparseJacobianWorkspace& w, const std::vector<double>& inputs,
                std::vector<double>& values, std::vector<double>& entries, Reverse reverse) const {
        const auto& f = plan_->function;
        if (w.plan_ != plan_) throw std::invalid_argument("Incompatible sparse Jacobian workspace");
        if (&inputs == &values || &inputs == &entries || &values == &entries ||
            inputs.size() != f.inputCount() || values.size() != f.outputCount() ||
            entries.size() != nonzeros())
            throw std::invalid_argument("Invalid sparse Jacobian buffers");
        try {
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
        } catch (...) {
            const auto missing = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), missing);
            std::fill(entries.begin(), entries.end(), missing);
            throw;
        }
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

    void evaluate(SparseJacobianWorkspace& w, const std::vector<double>& inputs,
                  std::vector<double>& values, std::vector<double>& entries) const {
        replay(w, inputs, values, entries, [&](const auto& primal, auto& adjoints) {
            reverseRange(primal, adjoints, entries, 0, sweeps());
        });
    }
};

} // namespace adjointforge
