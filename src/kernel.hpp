#pragma once

#include "dispatch.hpp"

namespace adjointforge::detail {

template<class Ops>
inline void runPacked(const Block& block) {
    using Vec = typename Ops::Vec;
    constexpr Index width = Ops::width;
    const auto& p = block.program;
    const auto* nodes = p.nodes.data();
    double* v = block.values;
    auto read = [&](Index slot) { return Ops::load(v + width * slot); };
    auto store = [](double* dest, Vec x) {
        if (!Ops::finite(x)) throw std::overflow_error("Nonfinite SIMD result");
        Ops::store(dest, x);
    };
    for (Index i = p.inputs; i < p.nodes.size(); ++i) {
        const auto& n = nodes[i];
        double* dest = v + i * width;
        const Index a = n.a, b = n.b;
        switch (n.op) {
        case Op::constant: Ops::store(dest, Ops::splat(n.literal)); continue;
        case Op::add: store(dest, Ops::add(read(a), read(b))); continue;
        case Op::sub: store(dest, Ops::sub(read(a), read(b))); continue;
        case Op::mul: store(dest, Ops::mul(read(a), read(b))); continue;
        case Op::div:
            if (Ops::anyZero(read(b))) throw std::domain_error("Division by zero");
            store(dest, Ops::div(read(a), read(b)));
            continue;
        case Op::unary:
            if (n.unary == Unary::neg) { Ops::store(dest, Ops::neg(read(a))); continue; }
            if (n.unary == Unary::sqrt) { store(dest, Ops::root(read(a))); continue; }
            break;
        case Op::compare:
            Ops::store(dest, Ops::compare(n.comparison, read(a), read(b)));
            continue;
        case Op::choose:
            Ops::store(dest, Ops::select(read(a), read(b), read(n.c)));
            continue;
        case Op::binary:
            if (n.binary == Binary::minimum || n.binary == Binary::maximum) {
                const auto op = n.binary == Binary::minimum ? Comparison::le : Comparison::ge;
                const Vec useLeft = Ops::compare(op, read(a), read(b));
                Ops::store(dest, Ops::select(useLeft, read(a), read(b)));
                continue;
            }
            break;
        case Op::fused: break;
        case Op::input: continue;
        }
        laneForward(block, i, width);
    }

    auto* adj = block.adjoints;
    if (!adj) return;
    const Vec zero = Ops::splat(0.0);
    for (Index k = 0; k < p.nodes.size(); ++k) Ops::store(adj + k * width, zero);
    Ops::store(adj + p.outputs[block.output] * width, Ops::splat(1.0));
    auto add = [&](Index k, Vec delta) {
        if (nodes[k].active) {
            double* ptr = adj + k * width;
            store(ptr, Ops::add(Ops::load(ptr), delta));
        }
    };
    for (Index i = p.nodes.size(); i-- > p.inputs;) {
        const auto& n = nodes[i];
        if (!n.active) continue;
        const Vec d = Ops::load(adj + i * width);
        const Index a = n.a, b = n.b;
        switch (n.op) {
        case Op::input:
        case Op::constant:
        case Op::compare: continue;
        case Op::add: add(a, d); add(b, d); continue;
        case Op::sub:
            if (a != b) { add(a, d); add(b, Ops::neg(d)); }
            continue;
        case Op::mul:
            add(a, Ops::mul(d, read(b)));
            add(b, Ops::mul(d, read(a)));
            continue;
        case Op::choose:
            add(b, Ops::select(read(a), d, zero));
            add(n.c, Ops::select(read(a), zero, d));
            continue;
        case Op::unary:
            if (n.unary == Unary::neg) { add(a, Ops::neg(d)); continue; }
            if (n.unary == Unary::sqrt && !Ops::anyZero(read(i))) {
                add(a, Ops::div(d, Ops::add(read(i), read(i))));
                continue;
            }
            if (n.unary == Unary::log) { add(a, Ops::div(d, read(a))); continue; }
            break;
        case Op::binary:
        case Op::div:
        case Op::fused: break;
        }
        laneReverse(block, i, width);
    }
}

} // namespace adjointforge::detail
