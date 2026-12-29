#pragma once

#include "division.hpp"
#include "graph.hpp"
#include "scaled.hpp"

namespace adjointforge::detail {

// Indexing and accumulation are supplied by the scalar or packed workspace.
template<class Values, class Add>
inline void pullback(const std::vector<Node>& nodes, Index i, const Values& v,
                     double d, Add add) {
    const auto& n = nodes[i];
    const auto a = n.a, b = n.b;
    // Identical operands cancel exactly. Accumulating each term can
    // erase an existing gradient or overflow before cancellation.
    if (a == b && (n.op == Op::sub || n.op == Op::div)) return;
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
            add(a, std::fma(d, v[b], d));
            add(b, d * v[a]);
        } else if (b == n.c) {
            add(a, d * v[b]);
            add(b, std::fma(d, v[a], d));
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
    case Op::add: add(a, d); add(b, d); break;
    case Op::sub: add(a, d); add(b, -d); break;
    case Op::mul: add(a, d * v[b]); add(b, d * v[a]); break;
    case Op::div:
        add(a, d / v[b]);
        add(b, -detail::denominatorContribution(d, v[a], v[b], v[i]));
        break;
    }
}

} // namespace adjointforge::detail
