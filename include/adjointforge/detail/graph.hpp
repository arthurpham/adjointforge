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

    Program(const Graph& graph, std::vector<Index> selected,
            const std::vector<double>& literals = {})
        : outputs(std::move(selected)), inputs(graph.inputs) {
        const auto& src = graph.nodes;
        // A slot is a reachability flag until the forward scan assigns
        // its compact index. Operands always precede their users.
        Index prefix = 0;
        for (Index id : outputs)
            if (id < src.size() && id >= prefix) prefix = id + 1;
        std::vector<Slot> slot(prefix);
        for (Index id : outputs)
            if (id < prefix) slot[id] = 1;
        Index count = inputs + literals.size();
        for (Index i = prefix; i-- > 0;) {
            const auto& n = src[i];
            if (!slot[i] || n.op == Op::input) continue;
            ++count;
            operands(n, [&](Index id) { slot[id] = 1; });
        }

        nodes.reserve(count);
        // Later declarations still occupy their original input positions,
        // even when all selected outputs precede those declarations.
        Node input{Op::input};
        input.active = true;
        nodes.resize(inputs, input);
        for (Index i = 0; i < prefix; ++i) {
            auto n = src[i];
            if (n.op == Op::input) {
                slot[i] = n.a;
            } else if (slot[i]) {
                // A snapshot keeps only callbacks reachable from its outputs.
                if (n.op == Op::custom) rules.try_emplace(n.rule, graph.rules.at(n.rule));
                n.active = false;
                operands(n, [&](Slot& id) {
                    id = slot[id];
                    n.active = n.active || nodes[id].active;
                });
                slot[i] = nodes.size();
                nodes.push_back(n);
            }
        }
        const Index firstLiteral = nodes.size();
        for (double value : literals) nodes.emplace_back(Op::constant, 0, 0, value);
        for (Index& id : outputs) {
            if (id < src.size()) id = slot[id];
            else id = firstLiteral + (id - src.size());
        }
    }

    // An archive already has inputs first, checked backward references
    // and no custom rules. Require every non-input to be reachable. Use
    // the activity bit as a temporary mark, then rebuild it in place.
    struct Ordered {};
    Program(Ordered, Graph&& graph, std::vector<Index> selected)
        : nodes(std::move(graph.nodes)), outputs(std::move(selected)), inputs(graph.inputs),
          rules(std::move(graph.rules)) {
        for (auto& n : nodes) n.active = false;
        for (Index id : outputs) nodes[id].active = true;
        for (Index i = nodes.size(); i-- > inputs;) {
            if (!nodes[i].active) throw std::invalid_argument("Unreachable graph node");
            operands(nodes[i], [&](Index id) { nodes[id].active = true; });
        }
        for (Index i = 0; i < inputs; ++i) {
            nodes[i].a = 0;
            nodes[i].active = true;
        }
        for (Index i = inputs; i < nodes.size(); ++i) {
            auto& n = nodes[i];
            n.active = false;
            operands(n, [&](Index id) { n.active = n.active || nodes[id].active; });
        }
    }

private:
    template<class N, class Visit>
    static void operands(N& n, Visit visit) {
        if (n.op == Op::constant || n.op == Op::input) return;
        visit(n.a);
        if (n.op != Op::unary) visit(n.b);
        if (n.ternary()) visit(n.c);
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
