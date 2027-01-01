#pragma once

#include "division.hpp"
#include "graph.hpp"
#include "scaled.hpp"
#include <algorithm>

namespace adjointforge::detail {

inline bool routesTangent(const Node& n) noexcept {
    return n.op == Op::choose || (n.op == Op::binary &&
        (n.binary == Binary::minimum || n.binary == Binary::maximum));
}

inline bool cancelsTangent(const Node& n) noexcept {
    return n.a == n.b && (n.op == Op::sub || n.op == Op::div ||
                           (n.op == Op::binary && n.binary == Binary::angle));
}

// Ties go to the first argument of min/max in both derivative directions.
template<class Values>
inline bool firstBranch(const Node& n, const Values& v) {
    if (n.op == Op::choose) return v[n.a] != 0.0;
    return n.binary == Binary::minimum ? v[n.a] <= v[n.b] : v[n.a] >= v[n.b];
}

template<class First, class Mark>
inline void tangentParents(const Node& n, First first, Mark mark) {
    if (!n.active || n.op == Op::compare || cancelsTangent(n)) return;
    if (routesTangent(n)) {
        if (n.op == Op::choose) mark(first() ? n.b : n.c);
        else mark(first() ? n.a : n.b);
    } else {
        mark(n.a);
        if (n.op != Op::unary) mark(n.b);
        if (n.op == Op::fused) mark(n.c);
    }
}

// Mark only paths that contribute to a derivative. A branch may have a
// well-defined value but a singular derivative, e.g. sqrt(0) in an unused arm.
// The topological sweep below replaces these marks in-place with tangents.
inline Index markPaths(const Program& p, const double* v, double* d, const Index* selected = nullptr) {
    const Index stop = selected ? (std::max)(p.inputs, *selected + 1) : p.nodes.size();
    std::fill_n(d, stop, 0.0);
    if (selected) d[*selected] = 1.0;
    else for (Index output : p.outputs) d[output] = 1.0;
    for (Index i = stop; i-- > p.inputs;) {
        if (!d[i]) continue;
        const auto& n = p.nodes[i];
        tangentParents(n, [&] { return firstBranch(n, v); }, [&](Index id) { d[id] = 1.0; });
    }
    return stop;
}

template<class Values>
inline double generalTangent(const Program& p, Index i, const Values& v, const Values& d,
                             double result) {
    const auto& n = p.nodes[i];
    const Index a = n.a, b = n.b;
    switch (n.op) {
    case Op::input: return d[i];
    case Op::constant:
    case Op::compare: return 0.0;
    case Op::choose: return v[a] != 0.0 ? d[b] : d[n.c];
    case Op::custom: {
        if (!d[a] && !d[b]) return 0.0;
        const auto g = customGradient(n, v[a], v[b]);
        return customDot(g.dx, d[a], g.dy, d[b]);
    }
    case Op::unary:
        return d[a] == 0.0 ? 0.0 : unaryPullback(n.unary, v[a], result, d[a]);
    case Op::add:
    case Op::sub:
    case Op::mul: break;
    case Op::div:
        if (a == b) return 0.0;
        return d[a] / v[b] - denominatorContribution(d[b], v[a], v[b], result);
    case Op::fused:
        if (a == n.c && b == n.c) return d[a] * (2.0 * v[a] + 1.0);
        if (a == n.c) return fusedMultiplyAdd(d[b], v[a], fusedMultiplyAdd(d[a], v[b], d[a]));
        return fusedMultiplyAdd(d[a], v[b], fusedMultiplyAdd(d[b], v[a], d[n.c]));
    case Op::binary: {
        if (n.binary == Binary::minimum) return v[a] <= v[b] ? d[a] : d[b];
        if (n.binary == Binary::maximum) return v[a] >= v[b] ? d[a] : d[b];
        if (a == b && n.binary == Binary::angle) return 0.0;
        // Apply each direction before rounding the local partial. This
        // retains scaled components even at extreme powers or norms.
        const auto terms = [&](double seed) {
            return binaryPullback(n.binary, v[a], v[b], result, seed, p.nodes[b].active);
        };
        const double left = d[a] == 0.0 ? 0.0 : terms(d[a]).first;
        const double right = d[b] == 0.0 ? 0.0 : terms(d[b]).second;
        return left + right;
    }
    }
    throw std::logic_error("Unknown tangent operation");
}

// Allow replay to inline arithmetic independently of the general rules.
template<class Values>
inline double tangentNode(const Program& p, Index i, const Values& v, const Values& d,
                          double result) {
    const auto& n = p.nodes[i];
    const Index a = n.a, b = n.b;
    if (n.op == Op::mul) return d[a] * v[b] + d[b] * v[a];
    if (n.op == Op::add) return d[a] + d[b];
    if (n.op == Op::sub) return d[a] - d[b];
    return generalTangent(p, i, v, d, result);
}

template<class Values>
inline double tangentNode(const Program& p, Index i, const Values& v, const Values& d) {
    return tangentNode(p, i, v, d, v[i]);
}

inline double tangent(const Program& p, Index i, const double* v, const double* d) {
    if (!d[i] || !p.nodes[i].active) return 0.0;
    return tangentNode(p, i, v, d);
}

inline void rowDirectional(const Program& p, const double* v, double* d,
                           const double* direction, double* result) {
    markPaths(p, v, d);
    for (Index i = 0; i < p.inputs; ++i) d[i] = direction[i];
    for (Index i = p.inputs; i < p.nodes.size(); ++i)
        d[i] = checked(tangent(p, i, v, d));
    for (Index i = 0; i < p.outputs.size(); ++i) result[i] = d[p.outputs[i]];
}

} // namespace adjointforge::detail
