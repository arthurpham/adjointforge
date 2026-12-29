#pragma once

#include "rows.hpp"
#include "vector_math.hpp"

namespace adjointforge::detail {

template<class Ops>
inline void packedTangents(const Block& block, double* d, Index column, bool nativeTangents) {
    using Vec = typename Ops::Vec;
    constexpr Index width = Ops::width;
    const auto& p = block.program;
    if (block.directional->mode == DirectionMode::dense) {
        // Form a group of identity columns directly in tangent storage.
        // Lanes beyond the matrix edge receive zero directions.
        for (Index i = 0; i < p.inputs; ++i) Ops::store(d + i * width, Ops::splat(0.0));
        for (Index j = 0; j < width && j < p.inputs - column; ++j)
            d[(column + j) * width + j] = 1.0;
    } else {
        readRows<Ops>(block.directional->directions, p.inputs, [&](Index k, Vec x) {
            Ops::store(d + k * width, x);
        });
    }
    const auto v = [&](Index slot) { return Ops::load(block.values + slot * width); };
    const auto t = [&](Index slot) { return Ops::load(d + slot * width); };
    const Vec zero = Ops::splat(0.0);
    const Span* next = nativeTangents ? block.native->tangent.data() : nullptr;
    for (Index i = p.inputs; i < p.nodes.size(); ++i) {
        if (next && i == next->begin) {
            next->run(block.values, block.adjoints);
            for (Index k = i; k < next->end; ++k)
                if (!Ops::finite(t(k))) throw std::overflow_error("Nonfinite compiled tangent");
            i = next->end - 1;
            ++next;
            continue;
        }
        const auto& n = p.nodes[i];
        const Index a = n.a, b = n.b;
        Vec value = zero;
        if (n.active) {
            switch (n.op) {
            case Op::input:
            case Op::constant:
            case Op::compare: break;
            case Op::add: value = Ops::add(t(a), t(b)); break;
            case Op::sub: value = Ops::sub(t(a), t(b)); break;
            case Op::mul:
                value = Ops::add(Ops::mul(t(a), v(b)), Ops::mul(t(b), v(a)));
                break;
            case Op::choose: value = Ops::select(v(a), t(b), t(n.c)); break;
            case Op::div:
                if (a == b) break;
                if (!p.nodes[b].active) { value = Ops::div(t(a), v(b)); break; }
                laneTangent(block, i, width, d);
                continue;
            case Op::unary:
                if (n.unary == Unary::neg) { value = Ops::neg(t(a)); break; }
                if (n.unary == Unary::log) { value = Ops::div(t(a), v(a)); break; }
                if (n.unary == Unary::log1p) {
                    value = Ops::div(t(a), Ops::add(Ops::splat(1.0), v(a)));
                    break;
                }
                if (block.math == MathMode::vectorMath && isNormalDistribution(n.unary) &&
                    normalDerivative<Ops>(n.unary, v(a), v(i), t(a), value)) break;
                if (n.unary == Unary::sqrt && !Ops::anyZero(v(i))) {
                    value = Ops::div(t(a), Ops::add(v(i), v(i)));
                    break;
                }
                if (n.unary == Unary::exp &&
                    !Ops::anyZero(Ops::compare(Comparison::gt, v(a), Ops::splat(expScaleThreshold)))) {
                    value = Ops::mul(t(a), v(i));
                    break;
                }
                laneTangent(block, i, width, d);
                continue;
            case Op::fused:
                if constexpr (width > 2) {
                    if (Ops::hasFma()) {
                        // Match the nested rounding order of tangentNode.
                        if (a == n.c && b == n.c)
                            value = Ops::mul(t(a), Ops::add(Ops::add(v(a), v(a)), Ops::splat(1.0)));
                        else if (a == n.c)
                            value = Ops::fused(t(b), v(a), Ops::fused(t(a), v(b), t(a)));
                        else
                            value = Ops::fused(t(a), v(b), Ops::fused(t(b), v(a), t(n.c)));
                        break;
                    }
                }
                [[fallthrough]];
            case Op::custom:
            case Op::binary:
                laneTangent(block, i, width, d);
                continue;
            }
        }
        if (!Ops::finite(value)) throw std::overflow_error("Nonfinite packed tangent");
        Ops::store(d + i * width, value);
    }
}

// Add bar[i] times the directional derivative of the local partial.
// The derivative of the incoming adjoint is propagated separately.
template<class Ops>
inline void packedCurvature(const Block& block, Index i, const double* d, double* db) {
    using Vec = typename Ops::Vec;
    constexpr Index width = Ops::width;
    const auto& nodes = block.program.nodes;
    const auto& n = nodes[i];
    if (n.op != Op::mul && n.op != Op::fused && n.op != Op::unary &&
        n.op != Op::binary && n.op != Op::div && n.op != Op::custom) return;
    if (n.op == Op::unary && (n.unary == Unary::neg || n.unary == Unary::abs)) return;
    const Vec seed = Ops::load(block.adjoints + i * width);
    if (Ops::allZero(seed)) return;
    const auto add = [&](Index slot, Vec delta) {
        if (!nodes[slot].active) return;
        auto* dest = db + slot * width;
        const Vec sum = Ops::add(Ops::load(dest), delta);
        if (!Ops::finite(sum)) throw std::overflow_error("Nonfinite packed curvature");
        Ops::store(dest, sum);
    };
    if (n.op == Op::mul || n.op == Op::fused) {
        add(n.a, Ops::mul(seed, Ops::load(d + n.b * width)));
        add(n.b, Ops::mul(seed, Ops::load(d + n.a * width)));
        return;
    }
    if (n.op == Op::unary && block.math == MathMode::vectorMath &&
        isNormalDistribution(n.unary)) {
        const Vec x = Ops::load(block.values + n.a * width);
        const Vec dx = Ops::load(d + n.a * width);
        if (Ops::allZero(dx)) return;
        Vec term;
        if (normalCurvature<Ops>(n.unary, x, seed, dx, term)) {
            add(n.a, term);
            return;
        }
    }
    if (n.op == Op::unary && n.unary == Unary::exp) {
        const Vec factor = Ops::load(block.values + i * width);
        const Vec product = Ops::mul(seed, Ops::load(d + n.a * width));
        if (Ops::normal(factor) && Ops::normal(product)) {
            add(n.a, Ops::mul(product, factor));
            return;
        }
    }
    if (n.op == Op::unary &&
        (n.unary == Unary::log || n.unary == Unary::log1p || n.unary == Unary::sqrt)) {
        const Vec dx = Ops::load(d + n.a * width);
        if (Ops::allZero(dx)) return;
        const Index slot = n.a;
        const Vec product = Ops::mul(seed, dx);
        // Keep the scaled scalar order of products and repeated divisions.
        // Fall back before writing if a step loses range. Even a rounded
        // zero can correspond to a recoverable nonzero curvature.
        Vec term;
        if (n.unary == Unary::sqrt) {
            // The root rule divides by y three times. Keep all three
            // divisions explicit, including in the Win32 AVX-512 kernel.
            const Vec y = Ops::load(block.values + i * width);
            term = Ops::mul(Ops::splat(-0.25), product);
            if (!Ops::normal(term) || Ops::anyZero(y)) return laneCurvature(block, i, width, d, db);
            term = Ops::div(term, y);
            if (!Ops::normal(term)) return laneCurvature(block, i, width, d, db);
            term = Ops::div(term, y);
            if (!Ops::normal(term)) return laneCurvature(block, i, width, d, db);
            term = Ops::div(term, y);
        } else {
            Vec x = Ops::load(block.values + slot * width);
            if (n.unary == Unary::log1p) x = Ops::add(Ops::splat(1.0), x);
            term = Ops::neg(product);
            if (!Ops::normal(term) || Ops::anyZero(x)) return laneCurvature(block, i, width, d, db);
            term = Ops::div(term, x);
            if (!Ops::normal(term)) return laneCurvature(block, i, width, d, db);
            term = Ops::div(term, x);
        }
        if (!Ops::normal(term)) return laneCurvature(block, i, width, d, db);
        add(slot, term);
        return;
    }
    laneCurvature(block, i, width, d, db);
}

} // namespace adjointforge::detail
