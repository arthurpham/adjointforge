#pragma once

#include <adjointforge/detail/graph.hpp>
#include <new>

namespace adjointforge::detail {

// All output seeds are live together. A pullback reads its seed and
// accumulates into each parent before the seed's storage becomes free.
// Inputs keep their declaration-order slots for the final transpose.
struct ReverseSlots {
    static constexpr unsigned shift = 29;
    static constexpr std::uint32_t mask = (1u << shift) - 1;
    std::vector<std::uint32_t> entries;
    Index count = 0;

    Index operator[](Index node) const noexcept { return entries[node] & mask; }
    // A bit per argument tells the first writer to start from positive
    // zero. Repeated arguments set the bit on their first occurrence only.
    unsigned resets(Index node) const noexcept { return entries[node] >> shift; }

    static bool cancels(const Node& n) noexcept {
        return (n.op == Op::sub || n.op == Op::div) && n.a == n.b;
    }

    // A compiled sweep checks its remaining adjoints at the end. Reuse
    // only seeds whose nonfinite values necessarily reach an active parent
    // or a checked interpreter boundary. In particular x-x and x/x do not
    // propagate their seed. Keep those slots visible to the final scan.
    static bool propagates(const Node& n) noexcept {
        switch (n.op) {
        case Op::add:
        case Op::mul:
        case Op::fused: return true;
        case Op::sub:
        case Op::div: return n.a != n.b;
        case Op::unary:
            return n.unary == Unary::neg || n.unary == Unary::sqrt ||
                   n.unary == Unary::log || n.unary == Unary::log1p ||
                   n.unary == Unary::exp || n.unary == Unary::tan;
        default: return false;
        }
    }

    void prepare(const Program& p, Index lanes) {
        const Index size = p.nodes.size();
        // Keep small programs on the direct-index path. If an optional
        // map is too large or cannot be allocated, replay stays dense.
        if (size - p.inputs < 256 || size > mask) return;
        try {
            constexpr auto unused = (std::numeric_limits<std::uint32_t>::max)();
            std::vector<std::uint32_t> slots(size, unused), free;
            std::uint32_t next = 0;
            for (Index i = 0; i < p.inputs; ++i) slots[i] = next++;
            for (Index output : p.outputs)
                if (slots[output] == unused) slots[output] = next++;

            // A node used only in comparisons or cancellations can have no
            // writer. All such seeds share one read-only, cleared slot.
            std::uint32_t zero = unused;
            for (Index i = size; i-- > p.inputs;) {
                const auto& n = p.nodes[i];
                if (!n.active) continue;
                if (slots[i] == unused) {
                    if (zero == unused) zero = next++;
                    slots[i] = zero;
                }
                if (n.op == Op::compare || cancels(n)) continue;
                const auto seed = slots[i];
                std::uint32_t bit = 1u << shift;
                Program::operands(n, [&](Index id) {
                    if (p.nodes[id].active && slots[id] == unused) {
                        if (free.empty()) slots[id] = next++;
                        else {
                            slots[id] = free.back();
                            free.pop_back();
                            slots[i] |= bit;
                        }
                    }
                    bit <<= 1;
                });
                if (seed != zero && propagates(n)) free.push_back(seed);
            }
            // Charge the shared table and a native zero vector against
            // savings from a single gradient workspace before keeping it.
            const auto saved = static_cast<std::uint64_t>(size - next) * lanes;
            if (saved <= lanes + (size + 1)/2) return;
            count = next;
            entries.swap(slots);
        } catch (const std::bad_alloc&) {
        } catch (const std::length_error&) {
        }
    }
};

} // namespace adjointforge::detail
