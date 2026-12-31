#pragma once

#include "dispatch.hpp"
#include "hvp_kernel.hpp"
#include "vector_math.hpp"
#include <algorithm>

namespace adjointforge::detail {

// Revisit only the few explicitly allowed operations in a released
// argument. Stop at a saved primal. Each arm uses the original SIMD
// operator, including the same rounding and ordering of the operands.
template<class Ops>
typename Ops::Vec recoverArgument(const Block& block, Index i) {
    if (!block.reverse->temporary(i))
        return Ops::load(block.values + Ops::width * block.primal(i));
    const auto& n = block.program.nodes[i];
    const auto a = recoverArgument<Ops>(block, n.a);
    switch (n.op) {
    case Op::unary: return Ops::neg(a);
    case Op::add: return Ops::add(a, recoverArgument<Ops>(block, n.b));
    case Op::sub: return Ops::sub(a, recoverArgument<Ops>(block, n.b));
    case Op::mul: return Ops::mul(a, recoverArgument<Ops>(block, n.b));
    case Op::div: return Ops::div(a, recoverArgument<Ops>(block, n.b));
    default: throw std::logic_error("Invalid compact exponential argument");
    }
}

template<class Ops, bool compact = false>
inline void packedPullback(const Block& block, double* adj, Index i, bool native,
                           bool regularExp = false) {
    using Vec = typename Ops::Vec;
    constexpr Index width = Ops::width;
    const auto& p = block.program;
    const auto* nodes = p.nodes.data();
    double* v = block.values;
    auto read = [&](Index slot) { return Ops::load(v + width * block.primal(slot)); };
    auto store = [](double* dest, Vec x) {
        if (!Ops::finite(x)) throw std::overflow_error("Nonfinite SIMD result");
        Ops::store(dest, x);
    };
    const Vec zero = Ops::splat(0.0);
    const auto at = [&](Index k) {
        if constexpr (compact) k = (*block.reverse)[k];
        return adj + k * width;
    };
    auto add = [&](Index k, Vec delta) {
        if (nodes[k].active) {
            double* ptr = at(k);
            store(ptr, Ops::add(Ops::load(ptr), delta));
        }
    };
    const auto& n = nodes[i];
    if (!n.active) return;
    if constexpr (compact) {
        // A lane rule may skip a zero seed or update only one branch.
        // Reset all reused operands before any such early return.
        const auto mask = block.reverse->resets(i);
        if (mask & 1u) Ops::store(at(n.a), zero);
        if (mask & 2u) Ops::store(at(n.b), zero);
        if (mask & 4u) Ops::store(at(n.c), zero);
    }
    const Vec d = Ops::load(at(i));
    if (native && !Ops::finite(d)) throw std::overflow_error("Nonfinite compiled derivative");
    const Index a = n.a, b = n.b;
    switch (n.op) {
    case Op::input:
    case Op::constant:
    case Op::compare: return;
    case Op::add: add(a, d); add(b, d); return;
    case Op::sub:
        if (a != b) { add(a, d); add(b, Ops::neg(d)); }
        return;
    case Op::mul:
        if (nodes[a].active) add(a, Ops::mul(d, read(b)));
        if (nodes[b].active) add(b, Ops::mul(d, read(a)));
        return;
    case Op::choose:
        add(b, Ops::select(read(a), d, zero));
        add(n.c, Ops::select(read(a), zero, d));
        return;
    case Op::unary:
        if (n.unary == Unary::neg) { add(a, Ops::neg(d)); return; }
        if (n.unary == Unary::sqrt && !Ops::anyZero(read(i))) {
            add(a, Ops::div(d, Ops::add(read(i), read(i))));
            return;
        }
        if (n.unary == Unary::log) { add(a, Ops::div(d, read(a))); return; }
        if (n.unary == Unary::log1p) {
            add(a, Ops::div(d, Ops::add(Ops::splat(1.0), read(a))));
            return;
        }
        if (n.unary == Unary::exp) {
            if (!regularExp) {
                if constexpr (compact) {
                    // Forward temporaries are dead. Give the checked lane
                    // rule its original input in the same slot it used then.
                    if (block.reverse->temporary(a))
                        Ops::store(v + width * block.primal(a), recoverArgument<Ops>(block, a));
                }
                if (!Ops::all(Comparison::gt, read(a), Ops::splat(expScaleThreshold)))
                    break;
            }
            add(a, Ops::mul(d, read(i)));
            return;
        }
        if (block.math == MathMode::vectorMath && isNormalDistribution(n.unary)) {
            Vec delta;
            if (normalDerivative<Ops>(n.unary, read(a), read(i), d, delta)) {
                add(a, delta);
                return;
            }
        }
        if (n.unary == Unary::tan) {
            const Vec y = read(i);
            add(a, Ops::mul(d, Ops::add(Ops::splat(1.0), Ops::mul(y, y))));
            return;
        }
        if (n.unary == Unary::abs) {
            const auto x = read(a);
            const auto positive = Ops::select(Ops::compare(Comparison::gt, x, zero), d, zero);
            add(a, Ops::select(Ops::compare(Comparison::lt, x, zero), Ops::neg(d), positive));
            return;
        }
        break;
    case Op::custom: break; // caller-owned derivative, one scalar lane at a time
    case Op::binary:
        if (n.binary == Binary::minimum || n.binary == Binary::maximum) {
            const auto op = n.binary == Binary::minimum ? Comparison::le : Comparison::ge;
            const Vec left = Ops::compare(op, read(a), read(b));
            add(a, Ops::select(left, d, zero));
            add(b, Ops::select(left, zero, d));
            return;
        }
        break;
    case Op::div: {
        if (a == b) return;
        if (!nodes[b].active) { add(a, Ops::div(d, read(b))); return; }
        // Match denominatorContribution. A tiny quotient or a product
        // outside the normal range requires the scaled scalar formula.
        // Check before updating either input to avoid double counting.
        const Vec quotient = read(i);
        const Vec product = Ops::mul(d, quotient);
        if (!Ops::normal(quotient) || !Ops::normal(product)) break;
        if (nodes[a].active) add(a, Ops::div(d, read(b)));
        add(b, Ops::neg(Ops::div(product, read(b))));
        return;
    }
    case Op::fused:
        // Combine repeated partials before adding the old adjoint. A
        // separately rounded product could overflow or lose cancellation.
        if (a == n.c && b == n.c) {
            const auto x = read(a);
            add(a, Ops::mul(d, Ops::add(Ops::add(x, x), Ops::splat(1.0))));
            return;
        }
        if (a == n.c || b == n.c) {
            if constexpr (width > 2) {
                if (Ops::hasFma()) {
                    add(a, a == n.c ? Ops::fused(d, read(b), d) : Ops::mul(d, read(b)));
                    add(b, b == n.c ? Ops::fused(d, read(a), d) : Ops::mul(d, read(a)));
                    return;
                }
            }
            break;
        }
        add(a, Ops::mul(d, read(b)));
        add(b, Ops::mul(d, read(a)));
        add(n.c, d);
        return;
    }
    if (!Ops::allZero(d)) laneReverse(block, adj, i, width);
}

// Keep one interval covering the scaled exponential arguments. A
// grouped forward call contributes its entire span. Only intersecting
// pullbacks need the checked rules on a compact first-order plan.
struct ScaledRange {
    Index first;
    Index end = 0;

    void include(Index begin, Index limit) noexcept {
        first = (std::min)(first, begin);
        end = (std::max)(end, limit);
    }
    bool outside(Index begin, Index limit) const noexcept {
        return limit <= first || begin >= end;
    }
};

// A single strict range check establishes both that the fast math
// approximation is valid and that the ordinary derivative is safe.
// At -700 the vector price is still valid, but the pullback is scaled.
template<class Ops>
inline bool vectorExponential(typename Ops::Vec x, MathMode math, ScaledRange* scaled,
                              Index first, Index end) {
    constexpr double limit = -expScaleThreshold;
    static_assert(limit == 700.0);
    const bool packed = math != MathMode::standard;
    if (packed && Ops::all(Comparison::lt, Ops::magnitude(x), Ops::splat(limit)))
        return true;
    if (scaled && !Ops::all(Comparison::gt, x, Ops::splat(expScaleThreshold)))
        scaled->include(first, end);
    return packed && Ops::all(Comparison::le, Ops::magnitude(x), Ops::splat(limit));
}

// All arguments of a batch are ready. Keep the existing per-vector
// math policy and the scaled derivative guard. The enclosing span
// checks every result, including the inputs to the second native part.
template<class Ops>
inline void runExponentials(const ExpBatch& batch, double* v, MathMode math,
                            ScaledRange* scaled, Index end) {
    constexpr Index width = Ops::width;
    // Independent pairs let the compiler overlap the two polynomial
    // evaluations. An outlier and the remaining groups take the usual
    // per-vector path, preserving its exact library fallback policy.
    Index j = 0;
    if (math != MathMode::standard) {
        const auto limit = Ops::splat(-expScaleThreshold);
        for (; j+2 <= batch.count; j+=2) {
            const auto p0 = batch.slots[j];
            const auto x0 = Ops::load(v + width * p0.argument);
            const auto p1 = batch.slots[j+1];
            const auto x1 = Ops::load(v + width * p1.argument);
            if (Ops::all(Comparison::lt, Ops::magnitude(x0), limit) &&
                Ops::all(Comparison::lt, Ops::magnitude(x1), limit)) {
                Ops::store(v + width * p0.result, vectorExp<Ops>(x0));
                Ops::store(v + width * p1.result, vectorExp<Ops>(x1));
            } else break;
        }
    }
    for (; j < batch.count; ++j) {
        const auto pair = batch.slots[j];
        const auto* arg = v + width * pair.argument;
        auto* dest = v + width * pair.result;
        const auto x = Ops::load(arg);
        if (vectorExponential<Ops>(x, math, scaled, batch.begin, end)) {
            Ops::store(dest, vectorExp<Ops>(x));
        } else {
            for (Index k = 0; k < width; ++k) dest[k] = std::exp(arg[k]);
        }
    }
    batch.finish(v, nullptr);
}

// Test four vectors per branch on AVX. Never read beyond the checked
// range, which can end inside a region of reused temporaries.
template<class Ops>
inline bool finiteRange(const double* p, Index count) {
    constexpr Index width = Ops::width;
    Index k = 0;
    if constexpr (width >= 4) {
        for (; count - k >= 4; k += 4)
            if (!Ops::finiteFour(p + k*width)) return false;
    }
    for (; k < count; ++k)
        if (!Ops::finite(Ops::load(p + k*width))) return false;
    return true;
}

// Return whether native tangent rules may reuse this block's primal
// values. Keep the native workspace layout even if the guard fails.
template<class Ops>
inline bool runPacked(const Block& block) {
    using Vec = typename Ops::Vec;
    constexpr Index width = Ops::width;
    const auto& p = block.program;
    const auto* nodes = p.nodes.data();
    double* v = block.values;
    auto read = [&](Index slot) { return Ops::load(v + width * block.primal(slot)); };
    auto store = [](double* dest, Vec x) {
        if (!Ops::finite(x)) throw std::overflow_error("Nonfinite SIMD result");
        Ops::store(dest, x);
    };
    // Guard before the next region reuses temporary arguments. Checked
    // reverse execution needs the same information as the native sweep.
    ScaledRange scaled{p.nodes.size()};
    auto* guard = block.adjoints ? &scaled : nullptr;
    const Span* next = block.native ? block.native->forward.data() : nullptr;
    Index batch = 0;
    for (Index i = p.inputs; i < p.nodes.size(); ++i) {
        if (next && i == next->begin) {
            next->run(v, nullptr);
            if constexpr (width >= 4) {
                const auto& groups = block.native->exponentials;
                if (batch < groups.size() && groups[batch].begin == i)
                    runExponentials<Ops>(groups[batch++], v, block.math, guard, next->end);
            }
            // An invalid temporary can be hidden by a later operation
            // such as a reciprocal. Check the full region before continuing.
            const auto check = [&](Index first, Index count) {
                // For an empty range, first can still be a logical node
                // index beyond the end of the compact value buffer.
                if (count && !finiteRange<Ops>(v + width*first, count))
                    throw std::overflow_error("Nonfinite compiled value");
            };
            next->checkRanges(check);
            i = next->end - 1;
            ++next;
            continue;
        }
        const auto& n = nodes[i];
        double* dest = v + block.primal(i) * width;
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
            if (n.unary == Unary::exp) {
                const Vec x = read(a);
                if (vectorExponential<Ops>(x, block.math, n.active ? guard : nullptr, i, i+1)) {
                    store(dest, vectorExp<Ops>(x));
                    continue;
                }
            }
            if (block.math == MathMode::vectorMath) {
                Vec result;
                if (packedUnary<Ops>(n.unary, read(a), result)) {
                    store(dest, result);
                    continue;
                }
            }
            if (n.unary == Unary::neg) { Ops::store(dest, Ops::neg(read(a))); continue; }
            if (n.unary == Unary::abs) { Ops::store(dest, Ops::magnitude(read(a))); continue; }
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
        case Op::fused:
            if constexpr (width > 2) {
                if (Ops::hasFma()) {
                    store(dest, Ops::fused(read(a), read(b), read(n.c)));
                    continue;
                }
            }
            break;
        case Op::custom: break;
        case Op::input: continue;
        }
        laneForward(block, i, width);
    }

    auto* adj = block.adjoints;
    if (!adj) return false;
    // Directional sweeps use a direct layout and must switch together.
    bool nativeReverse = block.native && (!scaled.end || block.reverse);
    // A zero root needs a lane-wise seed check: zero adjoints are legal,
    // other seeds must report the singularity at the first affected row.
    if (nativeReverse) {
        for (Index root : block.native->roots) {
            if (Ops::anyZero(read(root))) {
                nativeReverse = false;
                break;
            }
        }
    }
    // For a JVP, the second buffer contains the directional values and
    // the unit constant for generated code. Skip reverse initialization.
    if (block.directional && block.directional->mode == DirectionMode::jvp)
        return nativeReverse;
    const Vec zero = Ops::splat(0.0);
    const auto count = block.reverse ? block.reverse->count : p.nodes.size();
    const auto seedAt = [&](Index k) {
        const auto id = p.outputs[k];
        return adj + (block.reverse ? (*block.reverse)[id] : id) * width;
    };
    // The skipped interval has a first writer for each input. A native
    // update starts at +0 and the interpreter clears before branching.
    // Always clear seeded or unused inputs and the shared zero slot.
    if (block.reverse) {
        for (Index k = 0; k < block.reverse->skipBegin; ++k) Ops::store(adj + k * width, zero);
    }
    const Index start = block.reverse ? block.reverse->skipEnd : 0;
    for (Index k = start; k < count; ++k) Ops::store(adj + k * width, zero);
    if (block.seeds) {
        // Several output indices may refer to a single graph node. Accumulate
        // in declaration order, checking intermediate sums just like reverse().
        readRows<Ops>(block.seeds, p.outputs.size(), [&](Index k, Vec seed) {
            auto* slot = seedAt(k);
            store(slot, Ops::add(Ops::load(slot), seed));
        });
    } else {
        Ops::store(seedAt(block.output), Ops::splat(1.0));
    }
    next = nativeReverse ? block.native->reverse.data() : nullptr;
    for (Index i = p.nodes.size(); i-- > p.inputs;) {
        if (next && i + 1 == next->end) {
            const auto& span = *next++;
            if (scaled.outside(span.begin, span.end)) {
                span.run(v, adj);
                i = span.begin;
                continue;
            }
        }
        if (block.reverse)
            packedPullback<Ops, true>(block, adj, i, next != nullptr, scaled.outside(i, i+1));
        else packedPullback<Ops>(block, adj, i, next != nullptr);
    }
    // Compiled updates accumulate into input and intermediate slots. An
    // infinite intermediate need not reach any input (e.g. x - x). Once
    // nonfinite, a slot cannot become finite through further additions.
    // Recycled seeds were already checked or propagated to a parent.
    if (nativeReverse && !finiteRange<Ops>(adj, count))
        throw std::overflow_error("Nonfinite compiled derivative");
    return nativeReverse;
}

template<class Ops>
inline const double* productSweep(const Block& block, Index column, bool nativeTangents) {
    const auto& p = block.program;
    constexpr Index width = Ops::width;
    const Index offset = (p.nodes.size() + (block.native ? 1u : 0u)) * width;
    auto* d = block.values + offset;
    auto* db = block.adjoints + offset;
    packedTangents<Ops>(block, d, column, nativeTangents);
    for (Index i = 0; i < p.nodes.size(); ++i) Ops::store(db + i * width, Ops::splat(0.0));
    const Span* next = block.native ? block.native->curvature.data() : nullptr;
    for (Index i = p.nodes.size(); i-- > p.inputs;) {
        if (next && i + 1 == next->end) {
            next->run(block.values, block.adjoints);
            i = next->begin;
            ++next;
            continue;
        }
        if (!p.nodes[i].active) continue;
        packedPullback<Ops>(block, db, i, next != nullptr);
        packedCurvature<Ops>(block, i, d, db);
    }
    if (next) {
        for (Index i = 0; i < p.nodes.size(); ++i)
            if (!Ops::finite(Ops::load(db + i * width)))
                throw std::overflow_error("Nonfinite compiled curvature");
    }
    return db;
}

template<class Ops>
inline void denseHessian(const Block& block) {
    constexpr Index width = Ops::width;
    const auto n = block.program.inputs;
    for (Index i = 0; i < n; ++i)
        Ops::store(block.values + i * width, Ops::splat(block.rowInputs[i]));
    // Primal and first-order adjoint slots are read-only across all columns.
    const bool nativeTangents = runPacked<Ops>(block);
    for (Index col = 0; col < n; col += width) {
        const auto* db = productSweep<Ops>(block, col, nativeTangents);
        for (Index row = 0; row < n; ++row) {
            auto* dest = block.directional->products + row * n + col;
            if (n - col >= width) Ops::store(dest, Ops::load(db + row * width));
            else {
                for (Index j = 0; j < n - col; ++j) dest[j] = db[row * width + j];
            }
        }
    }
}

template<class Ops>
inline void runBlock(const Block& block) {
    if (block.directional && block.directional->mode == DirectionMode::dense) return denseHessian<Ops>(block);
    const auto& p = block.program;
    const Index shared = block.reduction ? block.reduction->shared : 0;
    readRows<Ops>(block.rowInputs, p.inputs - shared, [&](Index k, typename Ops::Vec input) {
        Ops::store(block.values + (shared + k) * Ops::width, input);
    });
    const bool nativeTangents = runPacked<Ops>(block);
    // Delay publication until all requested sweeps have succeeded.
    if (block.reduction) {
        if (block.reduction->sums)
            sumRows<Ops>(block.values, p.outputs.size(), block.reduction->sums,
                         [&](Index i) { return block.primal(p.outputs[i]); });
        if (block.adjoints)
            sumRows<Ops>(block.adjoints, shared, block.reduction->gradients, [](Index i) { return i; });
        return;
    }
    if (block.directional && block.directional->mode == DirectionMode::jvp) {
        packedTangents<Ops>(block, block.adjoints, 0, nativeTangents);
        const auto output = [&](Index i) { return p.outputs[i]; };
        unpackRows<Ops>(block.values, p.outputs.size(), block.rowOutputs, output);
        unpackRows<Ops>(block.adjoints, p.outputs.size(), block.directional->products, output);
        return;
    }
    if (block.directional) {
        constexpr Index width = Ops::width;
        const auto* db = productSweep<Ops>(block, 0, nativeTangents);
        Ops::store(block.rowOutputs, Ops::load(block.values + p.outputs[block.output] * width));
        unpackRows<Ops>(db, p.inputs, block.directional->products, [](Index i) { return i; });
    } else {
        unpackRows<Ops>(block.values, p.outputs.size(), block.rowOutputs,
                        [&](Index i) { return block.primal(p.outputs[i]); });
    }
    if (block.rowGradients)
        unpackRows<Ops>(block.adjoints, p.inputs, block.rowGradients, [](Index i) { return i; });
}

} // namespace adjointforge::detail
