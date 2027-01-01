#pragma once

#include "division.hpp"
#include "graph.hpp"
#include "scaled.hpp"

namespace adjointforge::detail {

template<class Values, class Add>
inline void generalPullback(const std::vector<Node>& nodes, Index i, const Values& v,
                            double d, Add& add) {
    const auto& n = nodes[i];
    const auto a = n.a, b = n.b;
    switch (n.op) {
    case Op::input:
    case Op::constant: break;
    case Op::custom: {
        const auto g = customGradient(n, v[a], v[b]);
        if (a == b) add(a, customDot(g.dx, d, g.dy, d));
        else {
            add(a, g.dx*d);
            add(b, g.dy*d);
        }
        break;
    }
    case Op::unary:
        add(a, detail::unaryPullback(n.unary, v[a], v[i], d));
        break;
    case Op::compare: break;
    case Op::choose: add(v[a] != 0.0 ? b : n.c, d); break;
    case Op::fused:
        // Combine repeated operands before touching accumulated
        // adjoints. Large opposite terms can erase a small gradient.
        if (a == n.c && b == n.c) {
            add(a, d * (2.0 * v[a] + 1.0));
        } else if (a == n.c) {
            add(a, fusedMultiplyAdd(d, v[b], d));
            add(b, d * v[a]);
        } else if (b == n.c) {
            add(a, d * v[b]);
            add(b, fusedMultiplyAdd(d, v[a], d));
        } else {
            add(a, d * v[b]);
            add(b, d * v[a]);
            add(n.c, d);
        }
        break;
    case Op::binary: {
        if (a == b && n.binary == detail::Binary::angle) break;
        const auto partials = detail::binaryPullback(n.binary, v[a], v[b], v[i], d,
                                                     nodes[b].active);
        add(a, partials.first);
        add(b, partials.second);
        break;
    }
    case Op::add:
    case Op::sub:
    case Op::mul: throw std::logic_error("Expected a general pullback");
    case Op::div:
        if (a == b) return;
        add(a, d / v[b]);
        add(b, -detail::denominatorContribution(d, v[a], v[b], v[i]));
        break;
    }
}

// Keep these small rules inline in both dense and checkpoint sweeps.
// The workspace supplies indexing and checked accumulation.
template<class Values, class Add>
inline void pullback(const std::vector<Node>& nodes, Index i, const Values& v,
                     double d, Add add) {
    const auto& n = nodes[i];
    const Index a = n.a, b = n.b;
    if (n.op == Op::mul) {
        add(a, d * v[b]);
        add(b, d * v[a]);
    } else if (n.op == Op::add) {
        add(a, d);
        add(b, d);
    } else if (n.op == Op::sub) {
        // As with x/x, adding the two cancelling contributions separately
        // can erase a previously accumulated term or even overflow.
        if (a == b) return;
        add(a, d);
        add(b, -d);
    } else {
        generalPullback(nodes, i, v, d, add);
    }
}

// Checked scalar sweeps over borrowed numeric buffers. Workspace owns
// these arrays for ordinary replay. A SIMD retry can lend the same
// storage it was using for the speculative block.
inline void rowInputs(const Program& p, double* v, const double* data) {
    for (Index i = 0; i < p.inputs; ++i) v[i] = inputValue(data[i]);
}

inline void rowForward(const Program& p, double* v) {
    for (Index i = p.inputs; i < p.nodes.size(); ++i)
        v[i] = checked(evaluateNode(p.nodes, i, v));
}

// Several sweeps can share the same read-only primal. Nodes after the
// last seed cannot contribute, even when they retain old scratch values.
inline void propagate(const Program& p, const double* v, double* adj, Index stop) {
    const auto& nodes = p.nodes;
    auto add = [&](Index slot, double delta) {
        if (nodes[slot].active) adj[slot] = checked(adj[slot] + delta);
    };
    for (Index i = stop; i-- > p.inputs;) {
        const double d = adj[i];
        if (d == 0.0 || !nodes[i].active) continue;
        pullback(nodes, i, v, d, add);
    }
}

inline void rowReverse(const Program& p, const double* v, double* adj,
                       Index output, const double* seeds = nullptr) {
    Index stop = 0;
    if (seeds) {
        std::fill_n(adj, p.nodes.size(), 0.0);
        for (Index i = 0; i < p.outputs.size(); ++i) {
            const auto root = p.outputs[i];
            const auto seed = inputValue(seeds[i]);
            adj[root] = checked(adj[root] + seed);
            if (seed != 0.0) stop = (std::max)(stop, root + 1);
        }
    } else {
        const auto root = p.outputs.at(output);
        stop = (std::max)(p.inputs, root + 1);
        std::fill_n(adj, stop, 0.0);
        adj[root] = 1.0;
    }
    propagate(p, v, adj, stop);
}

} // namespace adjointforge::detail
