#pragma once

#include "adjointforge.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>

namespace adjointforge {
namespace detail {

// Preserve operand order, including for min/max ties. Signed zeros can
// change atan2 on the branch cut, so they must have distinct keys.
struct SameNode {
    bool operator()(const Node& x, const Node& y) const noexcept {
        if (x.op == Op::custom || y.op == Op::custom)
            return x.op == y.op && x.rule == y.rule && x.a == y.a && x.b == y.b;
        return x.op == y.op && x.unary == y.unary && x.binary == y.binary &&
               x.comparison == y.comparison && x.a == y.a && x.b == y.b &&
               x.c == y.c && x.literal == y.literal &&
               std::signbit(x.literal) == std::signbit(y.literal);
    }
};

struct NodeHash {
    Index operator()(const Node& n) const noexcept {
        Index key = n.op == Op::custom ? std::hash<const CustomRule*>{}(n.rule)
                                       : std::hash<double>{}(n.literal);
        auto mix = [&](Index x) {
            key ^= x + 0x9e3779b9U + (key << 6) + (key >> 2);
        };
        mix(static_cast<Index>(n.op));
        mix(static_cast<Index>(n.unary));
        mix(static_cast<Index>(n.binary));
        mix(static_cast<Index>(n.comparison));
        mix(n.a);
        mix(n.b);
        mix(n.c);
        return key;
    }
};
// Keep the first occurrence of each expression as an index into the
// immutable source. Reconstruct keys only on a hash collision and when
// emitting the result. Never store a second graph in the lookup table.
class ExpressionTable {
    const Program& source_;
    std::vector<Slot> slot_;
    std::vector<bool> live_;
    // Literal leaves already have storage. Allocate pages only where a
    // computed constant occurs, even if those operations are far apart.
    static constexpr Index pageSize = 256;
    std::vector<std::unique_ptr<double[]>> folded_;

    static bool folds(const Node& n) noexcept { return !n.active && n.op != Op::constant; }

    double literal(Index i) const {
        const auto& n = source_.nodes[i];
        return n.op == Op::constant ? n.literal : folded_[i/pageSize][i%pageSize];
    }

    void fold(Index i) {
        if (folded_.empty()) folded_.resize(1 + (source_.nodes.size() - 1)/pageSize);
        auto& page = folded_[i/pageSize];
        if (!page) page = std::make_unique<double[]>(pageSize);
        const auto& n = source_.nodes[i];
        const double b = n.op == Op::unary ? 0.0 : literal(n.b);
        const double c = n.ternary() ? literal(n.c) : 0.0;
        page[i%pageSize] = checked(compute(n, literal(n.a), b, c, false));
    }

    Node key(Index i) const {
        auto n = source_.nodes[i];
        if (!n.active) return Node{Op::constant, 0, 0, literal(i)};
        Program::operands(n, [&](Slot& id) { id = slot_[id]; });
        return n;
    }

    void identify() {
        for (Index i = 0; i < source_.inputs; ++i) {
            live_[i] = true;
            slot_[i] = i;
        }
        // Every source node has a checked index below the empty marker.
        // Leave at least one third of the buckets free, even without hits.
        const auto count = source_.nodes.size() - source_.inputs;
        constexpr auto empty = (std::numeric_limits<std::uint32_t>::max)();
        std::vector<std::uint32_t> table(count + count/2 + 1, empty);
        for (Index i = source_.inputs; i < source_.nodes.size(); ++i) {
            if (folds(source_.nodes[i])) fold(i);
            const auto node = key(i);
            auto pos = NodeHash{}(node) % table.size();
            while (table[pos] != empty && !SameNode{}(node, key(table[pos]))) {
                if (++pos == table.size()) pos = 0;
            }
            if (table[pos] == empty) {
                table[pos] = static_cast<std::uint32_t>(i);
                // Folded constants have no operands. Drop any earlier
                // constants that ceased to have users after folding.
                Program::operands(node, [&](Index id) { live_[id] = true; });
            }
            slot_[i] = table[pos];
        }
        for (Index id : source_.outputs) live_[slot_[id]] = true;
    }

public:
    explicit ExpressionTable(const Program& source)
        : source_(source), slot_(source.nodes.size()), live_(source.nodes.size()) {}

    std::shared_ptr<const Program> build() {
        identify(); // Release the buckets before allocating the final node array.
        Graph reduced;
        reduced.inputs = source_.inputs;
        reduced.nodes.reserve(static_cast<Index>(std::count(live_.begin(), live_.end(), true)));
        // Earlier source indices now map to final slots. The remaining
        // indices still reference their first occurrences in the source.
        for (Index i = 0; i < slot_.size(); ++i) {
            if (slot_[i] != i) {
                slot_[i] = slot_[slot_[i]];
            } else if (live_[i]) {
                const auto n = key(i);
                if (n.op == Op::custom) reduced.rules.try_emplace(n.rule, source_.rules.at(n.rule));
                slot_[i] = reduced.append(n);
            }
        }
        auto outputs = source_.outputs;
        for (auto& id : outputs) id = slot_[id];
        return std::make_shared<const Program>(Program::Ordered{}, std::move(reduced), std::move(outputs));
    }
};
} // namespace detail

// Optional preprocessing for repeated replay. The original function and
// any workspaces already associated with it remain valid.
inline Function optimize(const Function& source) {
    return Function(detail::ExpressionTable(*source.program_).build());
}

} // namespace adjointforge
