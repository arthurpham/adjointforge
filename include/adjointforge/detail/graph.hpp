#pragma once

#include "unary.hpp"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <utility>

namespace adjointforge::detail {

using Index = std::size_t;
enum class Op : unsigned char { input, constant, unary, add, sub, mul, div };

struct Node {
    Index a, b;
    double literal;
    Unary unary;
    Op op;
    bool active = false;

    Node(Op kind, Index first = 0, Index second = 0, double value = 0.0,
         Unary function = Unary::neg)
        : a(first), b(second), literal(value), unary(function), op(kind) {}
};

struct Graph {
    std::vector<Node> nodes;
    Index inputs = 0;

    Index append(Node n) {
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
        }

        nodes.reserve(count);
        nodes.resize(inputs, Node{Op::input});
        std::vector<Index> slot(src.size());
        for (Index i = 0; i < src.size(); ++i) {
            auto n = src[i];
            if (n.op == Op::input) {
                slot[i] = n.a;
                nodes[n.a].active = true;
            } else if (used[i]) {
                if (n.op != Op::constant) {
                    n.a = slot[n.a];
                    n.active = nodes[n.a].active;
                    if (n.op != Op::unary) {
                        n.b = slot[n.b];
                        n.active = n.active || nodes[n.b].active;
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

} // namespace adjointforge::detail
