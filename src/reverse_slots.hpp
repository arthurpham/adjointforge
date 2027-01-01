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
    // Half-open input interval initialized by its first pullbacks.
    std::uint32_t skipBegin = 0, skipEnd = 0;

    // Forward regions share the same temporary slots. Keep every value
    // read outside its region or by any derivative rule for the whole call.
    static constexpr Index region = 256;
    std::vector<std::uint32_t> values;
    Index valueCount = 0;
    Index firstTemporary = 0;

    Index primal(Index i) const noexcept {
        return values.empty() ? i : values[i];
    }

    // A nonfinite operand must stay nonfinite through the consumer, so
    // checking the last result of a chain also checks every earlier one.
    static bool chain(const Node& n) noexcept {
        return n.op == Op::add || n.op == Op::sub || n.op == Op::mul ||
               (n.op == Op::unary && n.unary == Unary::neg);
    }

    bool temporary(Index id) const noexcept {
        return !values.empty() && values[id] >= firstTemporary;
    }

    // Ordinary exponentials differentiate using their output. A very
    // negative argument may still be needed for a scaled pullback. Only
    // release it if the same packed operations can reproduce it from
    // permanent slots. Bound work across both branches of a reused DAG.
    static bool recoverable(const Program& p, const std::vector<std::uint32_t>& map,
                            Index id, unsigned& budget) noexcept {
        if (id < p.inputs || map[id] == 1) return true;
        const auto& n = p.nodes[id];
        if (!budget || (!chain(n) && n.op != Op::div)) return false;
        --budget;
        return recoverable(p, map, n.a, budget) &&
               (n.op == Op::unary || recoverable(p, map, n.b, budget));
    }

    void prepareValues(const Program& p, Index lanes) {
        const Index size = p.nodes.size();
        if (entries.empty() || size - p.inputs < 4096 || lanes < 4) return;
        try {
            constexpr auto adjacent = (std::numeric_limits<std::uint32_t>::max)();
            std::vector<std::uint32_t> map(size);
            for (Index id : p.outputs) map[id] = 1;
            for (Index i = p.inputs; i < size; ++i) {
                const auto& n = p.nodes[i];
                const Index first = i - (i - p.inputs) % region;
                // Literal vectors are loaded once, before the first block.
                if (n.op == Op::constant) map[i] = 1;
                // A consumer in another region always needs the primal.
                Program::operands(n, [&](Index id) {
                    if (id < first) map[id] = 1;
                    else if (map[id] != 1) {
                        // Only the immediately following arithmetic operation
                        // may overwrite this temporary. Any later reader
                        // cancels the offer, as does a reverse dependency.
                        map[id] = id+1 == i && chain(n) && chain(p.nodes[id]) ? adjacent : 0;
                    }
                });
                if (!n.active) continue;
                switch (n.op) {
                case Op::add:
                case Op::sub:
                case Op::compare: continue;
                case Op::mul:
                    if (p.nodes[n.a].active) map[n.b] = 1;
                    if (p.nodes[n.b].active) map[n.a] = 1;
                    continue;
                case Op::div:
                    if (!p.nodes[n.b].active) { map[n.b] = 1; continue; }
                    break;
                case Op::choose: map[n.a] = 1; continue;
                case Op::unary:
                    if (n.unary == Unary::neg) continue;
                    if (n.unary == Unary::exp) {
                        map[i] = 1;
                        unsigned budget = 16;
                        if (!recoverable(p, map, n.a, budget)) map[n.a] = 1;
                        continue;
                    }
                    break;
                default: break;
                }
                // General lane rules may inspect all operands and outputs.
                map[i] = 1;
                Program::operands(n, [&](Index id) { map[id] = 1; });
            }
            std::uint32_t next = 0;
            for (Index i = 0; i < size; ++i)
                if (i < p.inputs || map[i] == 1) map[i] = ++next;
            std::uint32_t high = next, cursor = next;
            for (Index i = 0; i < size; ++i) {
                if (i >= p.inputs && (i - p.inputs) % region == 0) cursor = next;
                if (map[i] == adjacent) continue;
                if (map[i]) --map[i];
                else map[i] = cursor++;
                high = (std::max)(high, cursor);
            }
            // Resolve adjacent chains from consumer to producer after
            // allocating the final destination of each chain.
            for (Index i = size; i-- > p.inputs;)
                if (map[i] == adjacent) map[i] = map[i+1];
            // Scalar retries borrow two full arrays from the packed buffer.
            const Index slots = (std::max)(Index(high), (2*size + lanes-1)/lanes);
            if (static_cast<std::uint64_t>(size - slots)*lanes <= (size+1)/2) return;
            firstTemporary = next;
            valueCount = slots;
            values.swap(map);
        } catch (const std::bad_alloc&) {
        } catch (const std::length_error&) {
        }
    }

    static Index decodeSlot(std::uint32_t entry) noexcept { return entry & mask; }
    Index operator[](Index node) const noexcept { return decodeSlot(entries[node]); }
    // A bit per argument tells the first writer to start from positive
    // zero. Repeated arguments set the bit on their first occurrence only.
    static unsigned decodeResets(std::uint32_t entry) noexcept { return entry >> shift; }
    unsigned resets(Index node) const noexcept { return decodeResets(entries[node]); }

    // Input nodes have no parents, so their first reset bit is free.
    // Record a single writer only for unseeded wide inputs.
    static constexpr auto single = 1u << shift;
    bool singleInput(Index id) const noexcept { return (entries[id] & single) != 0; }

    static bool cancels(const Node& n) noexcept {
        return (n.op == Op::sub || n.op == Op::div) && n.a == n.b;
    }

    // A comparison has no derivative. A selection with two passive
    // alternatives also writes no parent, even for an active condition.
    // These nodes must keep their own seeds visible to the final scan.
    static bool noContributions(const Program& p, const Node& n) noexcept {
        return n.op == Op::compare || cancels(n) ||
               (n.op == Op::choose && !p.nodes[n.b].active && !p.nodes[n.c].active);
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
            // At 128 AVX2 inputs the packed gradients already occupy
            // 4 KiB. Reuse the reset bits to initialize wide inputs at
            // first use. Inputs that are also outputs need their seeds.
            const bool wide = lanes >= 4 && p.inputs >= 128;
            constexpr auto written = unused - 1, repeated = unused - 2;
            auto next = static_cast<std::uint32_t>(p.inputs);
            if (!wide)
                for (std::uint32_t i = 0; i < next; ++i) slots[i] = i;
            for (Index id : p.outputs)
                if (slots[id] == unused)
                    slots[id] = id < p.inputs ? static_cast<std::uint32_t>(id) : next++;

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
                if (noContributions(p, n)) continue;
                const auto seed = slots[i];
                std::uint32_t bit = 1u << shift;
                Program::operands(n, [&](Index id) {
                    if (slots[id] == written) slots[id] = repeated;
                    else if (p.nodes[id].active && slots[id] == unused) {
                        if (id < p.inputs) {
                            // Reserve the original input position, never a free slot.
                            slots[id] = written;
                            slots[i] |= bit;
                        } else if (free.empty()) slots[id] = next++;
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
            // Charge the shared table and a one-vector margin against
            // savings from a single gradient workspace before keeping it.
            const auto saved = static_cast<std::uint64_t>(size - next) * lanes;
            if (saved <= lanes + (size + 1)/2) return;
            skipBegin = skipEnd = 0;
            if (wide) {
                // Skip only the longest run so clearing still takes at most
                // two ranges. Restore each input's declaration index.
                std::uint32_t start = 0;
                for (std::uint32_t i = 0; i < p.inputs; ++i) {
                    if (slots[i] != written && slots[i] != repeated) start = i+1;
                    else if (i+1 - start > skipEnd - skipBegin) {
                        skipBegin = start;
                        skipEnd = i+1;
                    }
                    slots[i] = i | (slots[i] == written ? single : 0u);
                }
            }
            count = next;
            entries.swap(slots);
        } catch (const std::bad_alloc&) {
        } catch (const std::length_error&) {
        }
    }
};

} // namespace adjointforge::detail
