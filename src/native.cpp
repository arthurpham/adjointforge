#include "native.hpp"
#include "cpu.hpp"
#include "jit_memory.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <new>

namespace adjointforge::detail {

static bool arithmetic(Op op) noexcept {
    return op == Op::add || op == Op::sub || op == Op::mul;
}

static bool simplePullback(const Node& n) noexcept {
    return arithmetic(n.op) || n.op == Op::div || n.op == Op::unary;
}

// Even when a store is omitted, overflow must reach a checked slot.
static bool forwardable(const Node& n) noexcept {
    return n.active && simplePullback(n) && ReverseSlots::propagates(n);
}

// Forward only the last contribution to a distinct active parent.
// Preloaded literals emit no reverse instructions. All other nodes
// stop the search, even if a later pullback also needs this seed.
static Index nextSeed(const Program& p, Index i, Index first) noexcept {
    const auto& n = p.nodes[i];
    if (!simplePullback(n) || (n.op != Op::unary && n.a == n.b)) return 0;
    while (i > first) {
        const auto& parent = p.nodes[--i];
        if (parent.op == Op::constant) continue;
        if (n.a != i && (n.op == Op::unary || n.b != i)) return 0;
        return forwardable(parent) ? i : 0;
    }
    return 0;
}

// Count only mandatory instructions for operations emitted in every
// mode. Ignore loads, displacements, other operations and entry/exit code.
// SSE2 and AVX2 instructions use at least four bytes, AVX-512 at least six.
bool exceedsArithmeticBudget(const Program& p, Index lanes, Sweeps sweeps, Index bytes,
                             const ReverseSlots* compact) noexcept {
    Index remaining = bytes / (lanes == 8 ? 6u : 4u);
    // The largest contribution is a multiplication of two active nodes.
    // Avoid the scan entirely on small and medium-sized graphs.
    const Index largest = sweeps == Sweeps::hvp ? 24u : (sweeps == Sweeps::jvp ? 6u : 8u);
    if (p.nodes.size() - p.inputs <= remaining / largest) return false;
    for (Index i = p.inputs; i < p.nodes.size(); ++i) {
        // Stop once even the most expensive remaining nodes cannot push
        // this lower bound over budget. Amortize the division over a block.
        if (i%256 == 0 && p.nodes.size() - i <= remaining / largest) return false;
        const auto& n = p.nodes[i];
        if (!arithmetic(n.op)) continue;
        Index cost = 2; // primal arithmetic and its store
        if (compact && !compact->values.empty() && i+1 < p.nodes.size() &&
            compact->values[i] == compact->values[i+1]) --cost;
        if (n.active) {
            const bool product = n.op == Op::mul;
            const bool both = p.nodes[n.a].active && p.nodes[n.b].active;
            // Each active parent gets an addition and a store, plus a
            // multiply for a product. Identical subtraction cancels.
            const Index reverse = n.op == Op::sub && n.a == n.b ? 0u :
                                  (both ? 2u : 1u) * (product ? 3u : 2u);
            if (sweeps != Sweeps::jvp) cost += reverse;
            if (compact && sweeps == Sweeps::firstOrder && lanes != 2 && reverse) {
                // A parent sum may stay in a register until its last
                // read. A direct handoff can also omit a redundant +0.
                cost -= both ? 2u : 1u;
                if (const auto next = nextSeed(p, i, p.inputs)) {
                    if (n.op == Op::add || (n.op == Op::sub && n.a == next)) --cost;
                }
            }
            if (sweeps != Sweeps::firstOrder) cost += product && both ? 4u : 2u;
            // Differentiated reverse repeats the pullback. Each mixed
            // product term adds a multiply, an addition and a store.
            if (sweeps == Sweeps::hvp) cost += reverse + (product && both ? 6u : 0u);
        }
        if (cost > remaining) return true;
        remaining -= cost;
    }
    return false;
}

namespace {

// Small, closed instruction set for arithmetic on packed double workspaces.
// The generated leaf functions use only volatile vector registers 0 to 5.
// Inputs, literals and signs stay in data buffers. Only checked slot offsets
// enter instructions. No external code, labels, relocations or calls.
//
// Specialize AVX plans once per layout. Direct plans, including JVP
// and HVP, have no shared slots, pending writes or pinned seeds.
// SSE2 only maps adjoints and can use one encoder for both layouts.
template<Index lanes_, bool compactAvx>
class Encoder {
    using Byte = std::uint8_t;
    static constexpr Index maxBytes = CodeMemory::limit;
    const bool fused_;
    const Program& p_;
    const Index nodeCount_;
    const ReverseSlots* slots_;
    std::shared_ptr<CodeMemory> storage_;
    Byte* code_ = nullptr;
    Index used_ = 0, capacity_ = 0;

    bool hasMap() const noexcept { return compactAvx || (lanes_ == 2 && slots_); }

    // First two pointer arguments under the Windows and System V ABIs.
#if defined(_WIN32)
    static constexpr Byte values = 1, adjoints = 2; // (E/R)CX and (E/R)DX
#else
    static constexpr Byte values = 7, adjoints = 6; // RDI and RSI
#endif
    static constexpr Byte plus = 0x58, minus = 0x5c, times = 0x59, divide = 0x5e;
    static constexpr Byte root = 0x51, bitXor = 0x57;

    void grow(Index extra, Index hint = 0) {
        if (extra > maxBytes - used_) throw std::length_error("JIT code budget exceeded");
        code_ = storage_->grow(used_ + extra, hint);
        if (!code_) throw std::bad_alloc();
        capacity_ = storage_->writable();
    }

    // Write each fixed-size instruction fragment with one bounds check.
    template<class... Bytes>
    void emit(Bytes... bytes) {
        constexpr Index length = sizeof...(Bytes);
        static_assert(length <= 16);
        if (length > capacity_ - used_) grow(length);
        const Byte data[]{static_cast<Byte>(bytes)...};
        std::memcpy(code_ + used_, data, length);
        used_ += length;
    }

    // VEX.vvvv and EVEX.vvvv encode the complemented first source. The
    // reserved field on moves and square roots must remain all ones.
    template<bool highBase = false, class... Tail>
    void instruction(Byte opcode, Byte left, Tail... tail) {
        const auto source = static_cast<Byte>(0xfd ^ (left << 3));
        constexpr Byte prefix = highBase ? 0xd1 : 0xf1;
        if (lanes_ == 2) emit(0x66, 0x0f, opcode, tail...);
        else if (lanes_ == 4) emit(0xc5, source, opcode, tail...);
        else if (opcode == bitXor)
            emit(0x62, prefix, source & 0x7f, 0x48, 0xef, tail...); // VPXORD needs only AVX-512F.
        else emit(0x62, prefix, source, 0x48, opcode, tail...);
    }

    // On x64, R8..R11 are caller-saved in both ABIs. Use each as a
    // second base for a run of nearby ZMM operands. A signed disp8
    // spans 256 consecutive slots with the base at the midpoint.
    static constexpr bool canRebase = compactAvx && lanes_ == 8 && sizeof(void*) == 8;
    std::array<std::uint32_t, 4> bases_{};
    bool rebase_ = false;
    int savedBytes_ = 0;

    // LEA takes seven bytes. Changing a disp32 to disp8 saves three.
    bool rebased(Byte opcode, Byte reg, Byte base, Index slot, Byte left) {
        const auto group = static_cast<std::uint32_t>(slot >> 8);
        const auto tag = (group << 3) | base;
        // Offset the primal index so corresponding primal and adjoint
        // groups can coexist. Collisions use the original ABI base.
        const auto index = (group + (base == values)) & 3u;
        if (bases_[index] != tag) {
            if (bases_[index]) return false;
            // Each register is initialized at most once in this region.
            // A midpoint fits the signed displacement whenever the slot does.
            const auto displacement = (group * 256u + 128u) * 64u;
            emit(0x4c, 0x8d, 0x80 | (index << 3) | base, displacement,
                 displacement >> 8, displacement >> 16, displacement >> 24);
            bases_[index] = tag;
            savedBytes_ -= 7;
        }
        // Clear the inverted EVEX.B bit to select a high base register.
        // Toggling bit 7 encodes (slot % 256) - 128 as a signed byte.
        savedBytes_ += 3;
        instruction<true>(opcode, left, 0x40 | (reg << 3) | index, (slot & 255) ^ 128);
        return true;
    }

    void memory(Byte opcode, Byte reg, Byte base, Index slot, Byte left = 0) {
        // Neither ABI uses a base that needs a SIB byte or mandatory
        // displacement. All EVEX memory operations here use a full vector
        // tuple, so their signed disp8 counts 64-byte slots instead of bytes.
        // Cache keys remain logical node IDs. Translate only the memory
        // access so a later occupant never hits the previous register.
        // SSE2 uses direct primal addresses even with compact adjoints.
        if (compactAvx && base == values && !slots_->values.empty())
            slot = slot == nodeCount_ ? slots_->valueCount : slots_->primal(slot);
        if (hasMap() && base == adjoints) {
            slot = slot < nodeCount_ ? (*slots_)[slot] : slots_->count + (slot - nodeCount_);
        }
        const auto address = static_cast<Byte>((reg << 3) | base);
        const auto bytes = static_cast<std::uint32_t>(slot * lanes_ * sizeof(double));
        const Index shortDisp = lanes_ == 8 ? slot : bytes;
        if (slot == 0) {
            instruction(opcode, left, address);
        } else if (shortDisp <= 127) {
            instruction(opcode, left, 0x40 | address, shortDisp);
        } else {
            if constexpr (canRebase) {
                if (rebase_ && rebased(opcode, reg, base, slot, left)) return;
            }
            instruction(opcode, left, 0x80 | address, bytes, bytes >> 8, bytes >> 16, bytes >> 24);
        }
    }

    // Cache the slot and the ABI base register in a single key. A zero
    // key denotes a free register or an unnamed temporary. The signed
    // displacement limit leaves 27 bits for a slot. Even the logical
    // zero at N+1 fits in 28 bits, leaving three bits for the base.
    // Ages reset in each region and a plan is bounded to 16 MiB.
    using Stamp = std::uint32_t;
    static Stamp key(Byte base, Index slot) noexcept {
        return static_cast<Stamp>((slot << 3) | base);
    }

    // Only the compact AVX encoder uses the high bit. Direct and
    // SSE2 lookups compare the entire key without unpacking it.
    static constexpr Stamp pending = 1u << 31;
    struct Resident {
        Stamp key;
        Stamp age;
        Stamp logicalKey() const noexcept { return compactAvx ? key & ~pending : key; }
    };
    static constexpr Byte count = 6;
    std::array<Resident, count> cache_{};
    Stamp tick_ = 0;
    // AVX arithmetic has a separate destination. Keep the incoming seed
    // and its successor resident until both parent updates have finished.
    Byte incoming_ = count, outgoing_ = count;
    Byte temporary_ = count;
    Index forwardTo_ = 0;

    Byte find(Byte base, Index slot) {
        const Stamp wanted = key(base, slot);
        for (Byte r = 0; r < count; ++r) {
            if (cache_[r].logicalKey() == wanted) {
                cache_[r].age = ++tick_;
                return r;
            }
        }
        return count;
    }

    void writeBack(Byte r) {
        if (cache_[r].key & pending) memory(0x11, r, adjoints, cache_[r].logicalKey() >> 3);
    }

    Byte victim(Byte pinned = count, Byte keep = count) {
        Byte oldest = count;
        Stamp age = (std::numeric_limits<Stamp>::max)();
        // The count sentinel sets one bit above the six candidates.
        auto reserved = (1u << pinned) | (1u << keep);
        if constexpr (compactAvx) reserved |= (1u << incoming_) | (1u << outgoing_);
        for (Byte r = 0; r < count; ++r) {
            if (cache_[r].age < age && !(reserved & (1u << r))) {
                age = cache_[r].age;
                oldest = r;
            }
        }
        if constexpr (compactAvx) writeBack(oldest);
        return oldest;
    }

    Byte read(Byte base, Index slot, Byte pinned = count, Byte keep = count) {
        auto r = find(base, slot);
        if (r == count) {
            r = victim(pinned, keep);
            memory(0x10, r, base, slot);
            cache_[r] = {key(base, slot), ++tick_};
        }
        return r;
    }

    void store(Byte reg, Byte base, Index slot) {
        if (compactAvx && forwardTo_ && base == adjoints && slot == forwardTo_) {
            outgoing_ = reg;
        } else if (compactAvx && base == adjoints &&
                   (slot < p_.inputs || forwardable(p_.nodes[slot]))) {
            // Eviction and span exit still publish every pending sum.
            // A later contribution can consume it without a round trip.
            cache_[reg] = {key(base, slot) | pending, ++tick_};
            return;
        } else {
            memory(0x11, reg, base, slot);
        }
        cache_[reg] = {key(base, slot), ++tick_};
    }

    void beginSeed(Index i, Index first) {
        forwardTo_ = nextSeed(p_, i, first);
        if (incoming_ != count) return;
        // A pending sum has reached its own pullback. Pin it until
        // both updates finish and retire its name in finishSeed before
        // another node can reuse its physical adjoint slot.
        const auto reg = find(adjoints, i);
        if (reg != count && (cache_[reg].key & pending)) {
            cache_[reg].key &= ~pending;
            incoming_ = reg;
        }
    }

    void finishSeed() {
        if (incoming_ != count) {
            // Both parent updates have read this seed. Retire it now so
            // the next product need not evict a live running gradient.
            // A forwarded copy changes names only after the second read.
            if (incoming_ == outgoing_)
                cache_[incoming_] = {key(adjoints, forwardTo_), ++tick_};
            else
                cache_[incoming_] = {};
        }
        incoming_ = outgoing_;
        outgoing_ = count;
    }

    void registers(Byte opcode, Byte dest, Byte rhs, Byte left = 0) {
        instruction(opcode, left, 0xc0 | (dest << 3) | rhs);
    }

    template<bool consumeRight = false>
    Byte apply(Byte opcode, Byte left, Byte base, Index slot, Byte keep = count) {
        // Legacy SSE2 arithmetic requires aligned memory and overwrites
        // the left input. Load a missing right input with MOVUPD and never
        // evict the left register while doing so. AVX can use memory directly.
        if constexpr (lanes_ == 2) {
            const auto right = read(base, slot, left, keep);
            registers(opcode, left, right);
            if constexpr (consumeRight) cache_[right] = {};
            cache_[left] = {};
            return left;
        }
        const auto right = find(base, slot);
        // Forwarding selected this immediate consumer as the last
        // reader. After the lookup, its temporary can be overwritten
        // regardless of which operand used it, even if both did.
        const auto dest = !cache_[left].key ? left :
            (compactAvx && temporary_ != count ? temporary_ : victim(keep));
        if (right == count) memory(opcode, dest, base, slot, left);
        else registers(opcode, dest, right, left);
        if constexpr (consumeRight) {
            if (right != count) cache_[right] = {};
        }
        cache_[dest] = {};
        return dest;
    }

    Byte positiveZero(Byte pinned = count) {
        const Index slot = nodeCount_ + 1;
        auto r = find(adjoints, slot);
        if (r == count) {
            r = victim(pinned);
            registers(bitXor, r, r, r);
            cache_[r] = {key(adjoints, slot), ++tick_};
        }
        return r;
    }

    // Updating an adjoint invalidates its previous register. We already
    // located it as either the right or left operand of the arithmetic.
    // Preserve +0 arithmetic, including the sign of a first -0 term.
    void accumulate(Index dest, Byte term, bool reset = false) {
        if (reset) {
            // Keep the read-only zero available for subsequent first writes.
            const auto zero = positiveZero(term);
            registers(plus, term, zero, term);
            store(term, adjoints, dest);
        } else {
            store(apply<true>(plus, term, adjoints, dest), adjoints, dest);
        }
    }

    void increment(Index dest, Index source, Byte opcode, bool reset) {
        // A forwarded seed is already an accumulated adjoint. Sums
        // start at +0 and addition or subtraction from such a sum cannot
        // produce -0 under round-to-nearest with gradual underflow.
        // Keep the first addition of every raw product, including -0.
        if (compactAvx && reset && opcode == plus && incoming_ != count) {
            if (forwardTo_ && dest == forwardTo_) {
                outgoing_ = incoming_;
                return;
            }
            if (dest < p_.inputs && slots_->singleInput(dest)) {
                memory(0x11, incoming_, adjoints, dest);
                return;
            }
        }
        const auto old = reset ? positiveZero() : read(adjoints, dest);
        // The update consumes the previous sum. The seed has
        // another logical name, even when physical slots are recycled.
        if (!reset) cache_[old] = {};
        const auto result = apply(opcode, old, adjoints, source);
        store(result, adjoints, dest);
    }

    // VFMADD231PD encodes accumulator += x * y with one rounding.
    // Only an explicit fused node may use it. Every operand is in a
    // volatile vector register, including repeated uses of the same slot.
    Byte fused(Byte sum, Byte x, Byte y) {
        const auto source = static_cast<Byte>(0xfd ^ (x << 3));
        const auto operands = static_cast<Byte>(0xc0 | (sum << 3) | y);
        if (lanes_ == 4) emit(0xc4, 0xe2, source, 0xb8, operands);
        else emit(0x62, 0xf2, source, 0x48, 0xb8, operands);
        cache_[sum] = {};
        return sum;
    }

    Byte fusedValues(Byte sum, Index x, Index y) {
        const auto left = read(values, x, sum);
        return fused(sum, left, read(values, y, sum, left));
    }

    // All three operands coincide. Use the same combined partial as the
    // scalar rule in both differentiation directions.
    Byte triplePartial(Index x) {
        const auto twice = apply(plus, read(values, x), values, x);
        return apply(plus, twice, adjoints, nodeCount_);
    }

    std::uint32_t prologue() {
        // Every entry is called independently with no live registers.
        cache_ = {};
        temporary_ = count;
        tick_ = 0;
        // Align each indirect-call target. Include the CET landing instruction.
        while (used_ % 16) emit(0x90);
        const auto offset = static_cast<std::uint32_t>(used_);
#if defined(_M_IX86) || defined(__i386__)
        emit(0xf3, 0x0f, 0x1e, 0xfb);
        // Win32 cdecl stack arguments into caller-saved ECX and EDX.
        emit(0x8b, 0x4c, 0x24, 0x04, 0x8b, 0x54, 0x24, 0x08);
#else
        emit(0xf3, 0x0f, 0x1e, 0xfa);
#endif
        return offset;
    }

    void epilogue() {
        if (lanes_ != 2) emit(0xc5, 0xf8, 0x77, 0xc3); // VZEROUPPER, RET
        else emit(0xc3);
    }

    // Retry an unprofitable region once with the ordinary addressing
    // mode. Each candidate is a leaf with no internal branches or labels.
    template<class Body>
    std::uint32_t region(Index length, Body body) {
        const auto start = used_;
        if constexpr (canRebase) {
            // Short regions seldom cover the LEA cost. On long sweeps
            // the four bases cover little of the working set. Near the
            // code limit leave room for a full trial, including alignment.
            rebase_ = !slots_->values.empty() && length >= 24 && length <= 4096 &&
                      length <= (maxBytes - used_) / 1024;
        }
        for (;;) {
            if constexpr (canRebase) {
                savedBytes_ = 0;
                if (rebase_) bases_ = {};
            }
            const auto offset = prologue();
            const auto initial = used_;
            body();
            if (initial == used_) {
                used_ = start;
                return 0;
            }
            if constexpr (canRebase) {
                if (savedBytes_ < 0) {
                    used_ = start;
                    rebase_ = false;
                    continue;
                }
            }
            epilogue();
            return offset;
        }
    }

    enum class Sweep { forward, reverse, tangent, curvature };

    bool supported(const Node& n, Sweep sweep) const noexcept {
        const bool reverse = sweep == Sweep::reverse;
        const bool second = sweep == Sweep::tangent || sweep == Sweep::curvature;
        switch (n.op) {
        case Op::fused:
            // A distinct addend needs only multiply and add for the
            // pullback. This part is available even on SSE2.
            return fused_ || ((reverse || sweep == Sweep::curvature) &&
                              n.a != n.c && n.b != n.c);
        case Op::constant: // Preloaded during workspace preparation.
        case Op::add:
        case Op::sub:
        case Op::mul: return true;
        case Op::div:
            if (second) return !p_.nodes[n.b].active;
            return !reverse || n.a == n.b || !p_.nodes[n.b].active;
        case Op::unary:
            if (n.unary == Unary::neg) return true;
            if (sweep == Sweep::curvature) return false;
            if (n.unary == Unary::sqrt) return true;
            return (reverse || sweep == Sweep::tangent) &&
                   (n.unary == Unary::log || n.unary == Unary::exp ||
                    n.unary == Unary::log1p || n.unary == Unary::tan);
        default: return false;
        }
    }

    bool sharedResult(Index i, Index end) const noexcept {
        return compactAvx && !slots_->values.empty() && i+1 < end &&
               slots_->values[i] == slots_->values[i+1];
    }

    void forward(Index i, bool passOn) {
        const auto& n = p_.nodes[i];
        if (n.op == Op::constant) return;
        if (n.op == Op::fused) {
            store(fusedValues(read(values, n.c), n.a, n.b), values, i);
            return;
        }
        if (n.op == Op::unary && n.unary == Unary::sqrt) {
            const auto src = lanes_ == 2 ? read(values, n.a) : find(values, n.a);
            const auto dest = victim();
            if (src == count) memory(root, dest, values, n.a);
            else registers(root, dest, src);
            store(dest, values, i);
            return;
        }
        // The previous result may be the right operand. Keep it
        // resident until the left operand has been loaded.
        const auto left = read(values, n.a, temporary_);
        Byte result;
        switch (n.op) {
        case Op::unary: result = apply(bitXor, left, values, nodeCount_); break;
        case Op::add: result = apply(plus, left, values, n.b); break;
        case Op::sub: result = apply(minus, left, values, n.b); break;
        case Op::mul: result = apply(times, left, values, n.b); break;
        case Op::div: result = apply(divide, left, values, n.b); break;
        default: throw std::logic_error("Invalid native operation");
        }
        temporary_ = count;
        if (passOn) {
            temporary_ = result;
            cache_[result] = {key(values, i), ++tick_};
        } else store(result, values, i);
    }

    // A tangent and a pullback use the same local derivative. The forward
    // sweep guards scaled exponentials and zero roots for both consumers.
    Byte unaryDerivative(Index i, Byte base, Index slot) {
        const auto& n = p_.nodes[i];
        if (n.unary == Unary::exp) return apply(times, read(base, slot), values, i);
        if (n.unary == Unary::log) return apply(divide, read(base, slot), values, n.a);

        // Form the denominator or multiplier first. Pin this temporary
        // when loading the seed, including on two-operand SSE2 targets.
        const auto one = nodeCount_;
        Byte factor;
        if (n.unary == Unary::sqrt) {
            factor = apply(plus, read(values, i), values, i);
        } else if (n.unary == Unary::log1p) {
            factor = apply(plus, read(values, n.a), adjoints, one);
        } else if (n.unary == Unary::tan) {
            const auto square = apply(times, read(values, i), values, i);
            factor = apply(plus, square, adjoints, one);
        } else {
            throw std::logic_error("Invalid native unary derivative");
        }
        const auto seed = read(base, slot, factor);
        registers(n.unary == Unary::tan ? times : divide, seed, factor, seed);
        cache_[seed] = {};
        // This form overwrites its seed. Retire that name now so
        // finishSeed cannot discard a pending input sum in its place.
        if (compactAvx && incoming_ == seed) incoming_ = count;
        return seed;
    }

    void reverse(Index i, Index offset = 0) {
        const auto& n = p_.nodes[i];
        const auto resets = hasMap() ? slots_->resets(i) : 0u;
        auto scaled = [&](Index dest, Byte opcode, Index factor, bool reset) {
            // The forwarded seed stays pinned for both products.
            const auto seed = incoming_ != count ? incoming_ : read(adjoints, offset + i);
            const auto term = apply(opcode, seed, values, factor);
            accumulate(offset + dest, term, reset);
        };
        if (n.op == Op::unary && n.unary != Unary::neg) {
            const auto term = unaryDerivative(i, adjoints, offset + i);
            accumulate(offset + n.a, term, (resets & 1u) != 0);
            return;
        }
        if (n.op == Op::div) {
            scaled(n.a, divide, n.b, (resets & 1u) != 0);
            return;
        }

        if (n.op == Op::fused) {
            // Contributions to a repeated addend must be combined before
            // adding the previous adjoint. A separate multiply can overflow.
            const auto updateFactor = [&](Index dest, Index factor, bool reset) {
                if (!p_.nodes[dest].active) return;
                if (dest != n.c) return scaled(dest, times, factor, reset);
                const auto seed = read(adjoints, offset + i);
                const auto term = fused(seed, seed, read(values, factor, seed));
                accumulate(offset + dest, term, reset);
            };
            if (n.a == n.c && n.b == n.c) {
                const auto term = apply(times, triplePartial(n.a), adjoints, offset + i);
                accumulate(offset + n.a, term, (resets & 1u) != 0);
                return;
            }
            updateFactor(n.a, n.b, (resets & 1u) != 0);
            updateFactor(n.b, n.a, (resets & 2u) != 0);
            if (n.a != n.c && n.b != n.c && p_.nodes[n.c].active) {
                increment(offset + n.c, offset + i, plus, (resets & 4u) != 0);
            }
            return;
        }
        auto update = [&](Index dest, Index factor, bool subtract, bool reset) {
            if (!p_.nodes[dest].active) return;
            if (n.op == Op::mul) scaled(dest, times, factor, reset);
            else increment(offset + dest, offset + i, subtract ? minus : plus, reset);
        };
        update(n.a, n.b, n.op == Op::unary, (resets & 1u) != 0);
        if (n.op != Op::unary) update(n.b, n.a, n.op == Op::sub, (resets & 2u) != 0);
    }

    // The second half of each packed buffer follows the extra sign/unit
    // slot. All four sweeps therefore use the same two-pointer calling convention.
    void tangent(Index i) {
        const auto& n = p_.nodes[i];
        if (!n.active) return; // Passive tangent slots stay zero.
        const Index offset = nodeCount_ + 1;
        const Index a = n.a, b = n.b;
        Byte result;
        if (n.op == Op::fused) {
            if (a == n.c && b == n.c) {
                result = apply(times, triplePartial(a), values, offset + a);
            } else {
                // With a repeated first operand, accumulate da*b + da
                // before db*a. Otherwise start with db*a + dc.
                const Index inner = a == n.c ? a : b;
                const Index outer = a == n.c ? b : a;
                result = fusedValues(read(values, offset + n.c), offset + inner, outer);
                result = fusedValues(result, offset + outer, inner);
            }
        } else if (n.op == Op::mul) {
            // d(a*b) = da*b + db*a. Keep the first temporary live while
            // computing the second, even for an SSE2 load of the right operand.
            auto term = [&](Index x, Index y, Byte keep) {
                return apply(times, read(values, offset + x, keep), values, y, keep);
            };
            if (!p_.nodes[a].active) result = term(b, a, count);
            else {
                result = term(a, b, count);
                if (p_.nodes[b].active) {
                    const auto right = term(b, a, result);
                    registers(plus, result, right, result);
                }
            }
        } else if (n.op == Op::unary && n.unary != Unary::neg) {
            result = unaryDerivative(i, values, offset + a);
        } else {
            const auto left = read(values, offset + a);
            switch (n.op) {
            case Op::add: result = apply(plus, left, values, offset + b); break;
            case Op::sub: result = apply(minus, left, values, offset + b); break;
            case Op::div: result = apply(divide, left, values, b); break;
            case Op::unary: result = apply(bitXor, left, values, nodeCount_); break;
            default: throw std::logic_error("Invalid native tangent operation");
            }
        }
        store(result, values, offset + i);
    }

    void curvature(Index i) {
        const Index offset = nodeCount_ + 1;
        // First differentiate the incoming adjoint. Then differentiate
        // the local partial in the same accumulation order as scalar replay.
        reverse(i, offset);
        const auto& n = p_.nodes[i];
        if ((n.op != Op::mul && n.op != Op::fused) ||
            !p_.nodes[n.a].active || !p_.nodes[n.b].active) return;
        auto update = [&](Index dest, Index factor) {
            const auto term = apply(times, read(adjoints, i), values, offset + factor);
            accumulate(offset + dest, term);
        };
        update(n.a, n.b);
        update(n.b, n.a);
    }

    void ranges(Span& span) const {
        // Both classes of value have consecutive slots within a
        // region, even when a lane operation splits it into spans.
        static_assert(ReverseSlots::region <= (std::numeric_limits<std::uint16_t>::max)());
        for (Index k = span.end; k-- > span.begin;) {
            if (sharedResult(k, span.end)) continue;
            const auto id = slots_->values[k];
            if (id < slots_->firstTemporary) {
                span.retained = id;
                ++span.retainedCount;
            } else {
                span.temporaries = id;
                ++span.temporaryCount;
            }
        }
    }

    // Only native operations may move across exp. Stop at an interpreter
    // boundary, a temporary reuse boundary or a dependent exponential.
    Index batchExponentials(NativePlan& plan, Index first, Index limit) {
        enum Phase : Byte { early, exponential, late };
        std::array<Phase, ReverseSlots::region> schedule;
        ExpBatch batch;
        bool haveEarly = false, haveLate = false;
        Index i = first;
        for (; i < limit; ++i) {
            const auto& n = p_.nodes[i];
            const bool exp = n.op == Op::unary && n.unary == Unary::exp && n.active;
            if (!exp && !supported(n, Sweep::forward)) break;
            bool dependent = false;
            Program::operands(n, [&](Index id) {
                if (id >= first && schedule[id-first] != early) dependent = true;
            });
            if (exp) {
                if (dependent || batch.count == ExpBatch::capacity) break;
                schedule[i-first] = exponential;
                batch.slots[batch.count++] = {slots_->values[n.a], slots_->values[i]};
            } else {
                schedule[i-first] = dependent ? late : early;
                // Constants are already present in the workspace.
                if (n.op != Op::constant) {
                    if (dependent) haveLate = true;
                    else haveEarly = true;
                }
            }
        }
        if (batch.count < ExpBatch::minimum || !haveEarly || !haveLate) return first;
        const auto part = [&](Phase phase) {
            return region(i - first, [&] {
                for (Index k = first; k < i; ++k)
                    if (schedule[k-first] == phase)
                        forward(k, sharedResult(k, i) && schedule[k+1-first] == phase);
            });
        };
        auto& span = plan.forward.emplace_back(first, i, part(early), nullptr);
        ranges(span);
        batch.begin = span.begin;
        batch.offset = part(late);
        plan.exponentials.push_back(batch);
        return i;
    }

    void spans(std::vector<Span>& out, Sweep sweep, bool arithmeticOnly, NativePlan* batches = nullptr) {
        const bool backwards = sweep == Sweep::reverse || sweep == Sweep::curvature;
        const auto included = [&](const Node& n) {
            // Fixed reporting thresholds take no instructions in reverse.
            // A selection with an active branch stays in the interpreter.
            return supported(n, sweep) ||
                   (hasMap() && sweep == Sweep::reverse && ReverseSlots::noContributions(p_, n));
        };
        for (Index i = p_.inputs; i < nodeCount_;) {
            const Index first = i;
            Index limit = nodeCount_;
            if (compactAvx && sweep == Sweep::forward && !slots_->values.empty()) {
                // Check all temporary results before the next region reuses them.
                const Index left = ReverseSlots::region - (i - p_.inputs) % ReverseSlots::region;
                limit = (std::min)(limit, i + left);
                if (batches) {
                    i = batchExponentials(*batches, first, limit);
                    if (i != first) continue;
                }
            }
            if (arithmeticOnly) {
                i = limit;
            } else {
                if (!included(p_.nodes[i])) { ++i; continue; }
                do { ++i; } while (i < limit && included(p_.nodes[i]));
            }
            const auto offset = region(i - first, [&] {
                if (backwards) {
                    for (Index k = i; k-- > first;) {
                        // Neither reverse sweep emits a parent update for
                        // these nodes. Their own seeds remain checked.
                        const auto& node = p_.nodes[k];
                        if (!node.active || ReverseSlots::noContributions(p_, node)) continue;
                        if (sweep == Sweep::reverse) {
                            if constexpr (compactAvx) beginSeed(k, first);
                            reverse(k);
                            if constexpr (compactAvx) finishSeed();
                        } else if constexpr (!compactAvx) curvature(k);
                    }
                } else {
                    for (Index k = first; k < i; ++k) {
                        if (sweep == Sweep::forward) forward(k, sharedResult(k, i));
                        else if constexpr (!compactAvx) tangent(k);
                    }
                }
                if (compactAvx && sweep == Sweep::reverse)
                    for (Byte r = 0; r < count; ++r) writeBack(r);
            });
            if (!offset) continue;
            out.emplace_back(first, i, offset, nullptr);
            if (compactAvx && sweep == Sweep::forward && !slots_->values.empty())
                ranges(out.back());
        }
        if (backwards) std::reverse(out.begin(), out.end());
    }

public:
    Encoder(const Program& program, const ReverseSlots* slots)
        : fused_(lanes_ == 8 || (lanes_ == 4 && cpuFeatures().avx2Fma)), p_(program),
          nodeCount_(program.nodes.size()), slots_(slots) {}

    std::shared_ptr<const NativePlan> build(Sweeps sweeps) {
        const bool tangents = sweeps != Sweeps::firstOrder;
        // The last addressable slot is N for ordinary plans, 2*N for tangent code.
        // Divide before multiplying so the bound is also safe on Win32.
        if (nodeCount_ > (std::numeric_limits<std::int32_t>::max)() /
                             (lanes_ * sizeof(double)) / (tangents ? 2u : 1u)) return {};
        if (exceedsArithmeticBudget(p_, lanes_, sweeps, maxBytes, slots_)) return {};
        auto plan = std::make_shared<NativePlan>();
        // Reuse the root scan to estimate native volume. The estimates
        // cover common arithmetic chains and are only allocation hints.
        Index candidates = 0, exponentials = 0;
        bool arithmeticOnly = true;
        for (Index i = p_.inputs; i < nodeCount_; ++i) {
            const auto& n = p_.nodes[i];
            if (n.op == Op::constant) continue;
            if (arithmetic(n.op)) {
                ++candidates;
                continue;
            }
            arithmeticOnly = false;
            if (n.active && n.op == Op::unary && n.unary == Unary::sqrt)
                plan->roots.push_back(i);
            if (n.active && n.op == Op::unary && n.unary == Unary::exp) ++exponentials;
            if (supported(n, Sweep::forward) ||
                supported(n, sweeps == Sweeps::jvp ? Sweep::tangent : Sweep::reverse)) ++candidates;
        }
        if (!candidates) return {};
        const Index perNode = sweeps == Sweeps::hvp ? 176 : (sweeps == Sweeps::jvp ? 48 : 64);
        constexpr Index start = 16; // Keep the first entry away from the page boundary.
        storage_ = std::make_shared<CodeMemory>();
        grow(start, candidates > (maxBytes-start)/perNode ? maxBytes : start + candidates*perNode);
        used_ = start;
        spans(plan->forward, Sweep::forward, arithmeticOnly,
              exponentials >= ExpBatch::minimum ? plan.get() : nullptr);
        if (sweeps != Sweeps::jvp) spans(plan->reverse, Sweep::reverse, arithmeticOnly);
        if (tangents) spans(plan->tangent, Sweep::tangent, arithmeticOnly);
        if (sweeps == Sweeps::hvp) spans(plan->curvature, Sweep::curvature, arithmeticOnly);
        if (plan->forward.empty() && plan->reverse.empty() && plan->tangent.empty()) return {};
        if (!storage_->publish(used_)) return {};
        plan->storage = std::move(storage_);
        const auto* base = plan->storage->data();
        plan->bytes = used_;
        const auto entry = [&](Index offset) {
            return reinterpret_cast<Region>(reinterpret_cast<std::uintptr_t>(base + offset));
        };
        for (auto& batch : plan->exponentials) batch.finish = entry(batch.offset);
        for (auto* ranges : {&plan->forward, &plan->reverse, &plan->tangent, &plan->curvature}) {
            if (!tangents && ranges == &plan->tangent) continue;
            if (sweeps != Sweeps::hvp && ranges == &plan->curvature) continue;
            if (sweeps == Sweeps::jvp && ranges == &plan->reverse) continue;
            for (auto& range : *ranges) range.run = entry(range.offset);
            ranges->push_back({nodeCount_, 0, 0, nullptr}); // sentinel
        }
        return plan;
    }
};

template<Index lanes>
std::shared_ptr<const NativePlan> encode(const Program& p, Sweeps sweeps, const ReverseSlots* slots) {
    if constexpr (lanes != 2) {
        if (slots) return Encoder<lanes, true>(p, slots).build(Sweeps::firstOrder);
    }
    return Encoder<lanes, false>(p, slots).build(sweeps);
}

} // namespace

std::shared_ptr<const NativePlan> compileNative(const Program& program, Index lanes, Sweeps sweeps,
                                                const ReverseSlots* slots) {
    // Directional sweeps address workspaces by node, without slot reuse.
    if (slots && sweeps != Sweeps::firstOrder) return {};
    try {
        // Select the instruction format once per plan, outside the hot
        // emission path. The AVX2 FMA capability stays a runtime check.
        switch (lanes) {
        case 2: return encode<2>(program, sweeps, slots);
        case 4: return encode<4>(program, sweeps, slots);
        case 8: return encode<8>(program, sweeps, slots);
        default: return {};
        }
    } catch (const std::bad_alloc&) {
        return {}; // Optional temporary storage, especially on 32-bit hosts.
    } catch (const std::length_error&) {
        return {}; // Code budget exceeded. Retain the selected interpreter.
    }
}

} // namespace adjointforge::detail
