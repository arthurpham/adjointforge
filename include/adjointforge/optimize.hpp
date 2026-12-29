#pragma once

#include "adjointforge.hpp"
#include <functional>
#include <unordered_map>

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
} // namespace detail

// Optional preprocessing for repeated replay. The original function and
// any workspaces already associated with it remain valid.
inline Function optimize(const Function& source) {
    using namespace detail;
    const auto& program = *source.program_;
    Graph reduced;
    reduced.inputs = program.inputs;
    reduced.rules = program.rules;
    auto outputs = program.outputs;
    {
        // Release the temporary lookup table before final compaction.
        std::unordered_map<Node, Index, NodeHash, SameNode> unique;
        std::vector<Index> slot(source.nodeCount());
        std::vector<double> constants(source.nodeCount());
        for (Index i = 0; i < source.nodeCount(); ++i) {
            auto node = program.nodes[i];
            if (node.op == Op::input) {
                slot[i] = reduced.append(Node{Op::input, i});
                continue;
            }
            if (!node.active) {
                constants[i] = checked(evaluateNode(program.nodes, i, constants));
                node = Node{Op::constant, 0, 0, constants[i]};
            } else {
                node.a = slot[node.a];
                if (node.op != Op::unary) node.b = slot[node.b];
                if (node.ternary()) node.c = slot[node.c];
            }
            const auto entry = unique.emplace(node, reduced.nodes.size());
            if (entry.second) reduced.append(node);
            slot[i] = entry.first->second;
        }
        for (auto& index : outputs) index = slot[index];
    }
    return Function(std::make_shared<const Program>(reduced, std::move(outputs)));
}

} // namespace adjointforge
