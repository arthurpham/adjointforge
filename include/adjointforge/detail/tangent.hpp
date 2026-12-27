#pragma once

#include "division.hpp"
#include "graph.hpp"
#include <algorithm>

namespace adjointforge::detail {

// Mark only paths that contribute to a derivative. A branch may have a
// well-defined value but a singular derivative, e.g. sqrt(0) in an unused arm.
// The topological sweep below replaces these marks in-place with tangents.
inline void markPaths(const Program& p, const std::vector<double>& v,
                      std::vector<double>& d, const Index* selected = nullptr) {
    std::fill(d.begin(), d.end(), 0.0);
    if (selected) d[*selected] = 1.0;
    else {
        for (Index output : p.outputs) d[output] = 1.0;
    }
    for (Index i = p.nodes.size(); i-- > p.inputs;) {
        const auto& n = p.nodes[i];
        if (!d[i] || !n.active || n.op == Op::compare) continue;
        if (n.a == n.b && (n.op == Op::sub || n.op == Op::div ||
            (n.op == Op::binary && n.binary == Binary::angle))) continue;
        if (n.op == Op::choose) {
            d[v[n.a] != 0.0 ? n.b : n.c] = 1.0;
        } else if (n.op == Op::binary && n.binary == Binary::minimum) {
            d[v[n.a] <= v[n.b] ? n.a : n.b] = 1.0;
        } else if (n.op == Op::binary && n.binary == Binary::maximum) {
            d[v[n.a] >= v[n.b] ? n.a : n.b] = 1.0;
        } else {
            d[n.a] = 1.0;
            if (n.op != Op::unary) d[n.b] = 1.0;
            if (n.op == Op::fused) d[n.c] = 1.0;
        }
    }
}

template<class Values>
inline double tangentNode(const Program& p, Index i, const Values& v, const Values& d) {
    const auto& n = p.nodes[i];
    const Index a = n.a, b = n.b;
    switch (n.op) {
    case Op::input: return d[i];
    case Op::constant:
    case Op::compare: return 0.0;
    case Op::choose: return v[a] != 0.0 ? d[b] : d[n.c];
    case Op::unary:
        return d[a] == 0.0 ? 0.0 : unaryPullback(n.unary, v[a], v[i], d[a]);
    case Op::add: return d[a] + d[b];
    case Op::sub: return d[a] - d[b];
    case Op::mul: return d[a] * v[b] + d[b] * v[a];
    case Op::div:
        if (a == b) return 0.0;
        return d[a] / v[b] - denominatorContribution(d[b], v[a], v[b], v[i]);
    case Op::fused:
        if (a == n.c && b == n.c) return d[a] * (2.0 * v[a] + 1.0);
        if (a == n.c) return std::fma(d[b], v[a], std::fma(d[a], v[b], d[a]));
        return std::fma(d[a], v[b], std::fma(d[b], v[a], d[n.c]));
    case Op::binary: {
        if (n.binary == Binary::minimum) return v[a] <= v[b] ? d[a] : d[b];
        if (n.binary == Binary::maximum) return v[a] >= v[b] ? d[a] : d[b];
        if (a == b && n.binary == Binary::angle) return 0.0;
        // Apply each direction before rounding the local partial. This
        // retains scaled components even at extreme powers or norms.
        const auto terms = [&](double seed) {
            return binaryPullback(n.binary, v[a], v[b], v[i], seed, p.nodes[b].active);
        };
        const double left = d[a] == 0.0 ? 0.0 : terms(d[a]).first;
        const double right = d[b] == 0.0 ? 0.0 : terms(d[b]).second;
        return left + right;
    }
    }
    throw std::logic_error("Unknown tangent operation");
}

inline double tangent(const Program& p, Index i, const std::vector<double>& v,
                      const std::vector<double>& d) {
    if (!d[i] || !p.nodes[i].active) return 0.0;
    return tangentNode(p, i, v, d);
}

} // namespace adjointforge::detail
