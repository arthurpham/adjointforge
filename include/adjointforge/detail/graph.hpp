#pragma once

#include "binary.hpp"
#include "custom.hpp"
#include "unary.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace adjointforge::detail {

using Index = std::size_t;
enum class Op : unsigned char { input, constant, unary, add, sub, mul, div, binary, compare, choose, fused, custom };
enum class Comparison : unsigned char { lt, le, eq, ne, gt, ge };

inline bool compare(Comparison op, double x, double y) {
    switch (op) {
    case Comparison::lt: return x < y;
    case Comparison::le: return x <= y;
    case Comparison::eq: return x == y;
    case Comparison::ne: return x != y;
    case Comparison::gt: return x > y;
    case Comparison::ge: return x >= y;
    }
    throw std::logic_error("Unknown comparison");
}

// Keep public indices at size_t width. Check every transition into compact
// operand storage, including remapping during compaction and optimization.
class Slot {
    std::uint32_t id_;

public:
    static constexpr Index limit = (std::numeric_limits<std::uint32_t>::max)();

    Slot(Index id = 0) {
        if (id >= limit) throw std::length_error("Operand exceeds graph size limit");
        id_ = static_cast<std::uint32_t>(id);
    }

    operator Index() const noexcept { return id_; }
};

struct Node {
    // A custom operation has no literal. Its graph owns the pointed-to rule.
    union {
        double literal;
        const CustomRule* rule;
    };
    Slot a, b, c;
    Unary unary;
    Binary binary = Binary::power;
    Comparison comparison = Comparison::lt;
    Op op : 7;
    unsigned char active : 1;

    bool ternary() const noexcept { return op == Op::choose || op == Op::fused; }

    Node(Op kind, Index first = 0, Index second = 0, double value = 0.0,
         Unary function = Unary::neg)
        : literal(value), a(first), b(second), unary(function), op(kind), active(false) {}
};

static_assert(sizeof(Node) <= 24, "Unexpected recording node size");

// The same arithmetic applies to recorded nodes and passive scalars.
inline double compute(const Node& n, double a, double b, double c, bool exponentActive) {
    switch (n.op) {
    case Op::input: break;
    case Op::constant: return n.literal;
    case Op::unary: return unaryValue(n.unary, a);
    case Op::custom: return n.rule->value(a, b);
    case Op::compare: return compare(n.comparison, a, b);
    case Op::choose: return a != 0.0 ? b : c;
    case Op::fused: return std::fma(a, b, c);
    case Op::binary: return binaryValue(n.binary, a, b, exponentActive);
    case Op::add: return a + b;
    case Op::sub: return a - b;
    case Op::mul: return a * b;
    case Op::div:
        if (b == 0.0) throw std::domain_error("Division by zero");
        return a / b;
    }
    throw std::logic_error("Expected a computed operation");
}

// Input slots already contain their values before either pass.
inline double evaluateNode(const std::vector<Node>& nodes, Index i,
                           const std::vector<double>& v) {
    const auto& n = nodes[i];
    if (n.op == Op::input) return v[i];
    if (n.op == Op::constant) return n.literal;
    return compute(n, v[n.a], v[n.b], v[n.c], nodes[n.b].active);
}

struct Graph {
    std::vector<Node> nodes;
    Index inputs = 0;
    CustomRules rules;

    Index append(Node n) {
        if (nodes.size() >= Slot::limit) throw std::length_error("Graph node limit reached");
        nodes.push_back(n);
        return nodes.size() - 1;
    }
};

// A snapshot keeps every input slot, including unused inputs, in declaration
// order. Compact all other nodes to the ancestors of the chosen outputs.
struct Program {
    std::vector<Node> nodes;
    std::vector<Index> outputs;
    Index inputs;
    CustomRules rules;

    Program(const Graph& graph, std::vector<Index> selected)
        : outputs(std::move(selected)), inputs(graph.inputs) {
        const auto& src = graph.nodes;
        std::vector<unsigned char> used(src.size());
        for (Index id : outputs) used[id] = 1;
        Index count = inputs;
        for (Index i = src.size(); i-- > 0;) {
            const auto& n = src[i];
            if (!used[i] || n.op == Op::input) continue;
            ++count;
            if (n.op == Op::constant) continue;
            used[n.a] = 1;
            if (n.op != Op::unary) used[n.b] = 1;
            if (n.ternary()) used[n.c] = 1;
        }

        nodes.reserve(count);
        nodes.resize(inputs, Node{Op::input});
        std::vector<Slot> slot(src.size());
        for (Index i = 0; i < src.size(); ++i) {
            auto n = src[i];
            if (n.op == Op::input) {
                slot[i] = n.a;
                nodes[n.a].active = true;
            } else if (used[i]) {
                // A snapshot keeps only callbacks reachable from its outputs.
                if (n.op == Op::custom) rules.try_emplace(n.rule, graph.rules.at(n.rule));
                if (n.op != Op::constant) {
                    n.a = slot[n.a];
                    n.active = nodes[n.a].active;
                    if (n.op != Op::unary) {
                        n.b = slot[n.b];
                        n.active = n.active || nodes[n.b].active;
                    }
                    if (n.ternary()) {
                        n.c = slot[n.c];
                        n.active = n.active || nodes[n.c].active;
                    }
                }
                slot[i] = nodes.size();
                nodes.push_back(n);
            }
        }
        for (Index& id : outputs) id = slot[id];
    }
};

inline double inputValue(double x) {
    if (!std::isfinite(x)) throw std::domain_error("Expected a finite number");
    return x;
}

inline double checked(double x) {
    if (std::isnan(x)) throw std::domain_error("Undefined arithmetic result");
    if (!std::isfinite(x)) throw std::overflow_error("Nonfinite arithmetic result");
    return x;
}

inline CustomRule::Gradient customGradient(const Node& n, double a, double b) {
    const auto g = n.rule->gradient(a, b);
    return {checked(g.dx), checked(g.dy)};
}

} // namespace adjointforge::detail
