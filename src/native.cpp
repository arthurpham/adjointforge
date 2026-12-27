#include "native.hpp"
#include "cpu.hpp"
#include "jit_memory.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <new>

namespace adjointforge::detail {
namespace {

// Small, closed instruction set for arithmetic on packed double workspaces.
// The generated leaf functions use only volatile vector registers 0 to 5.
// Inputs, literals and signs stay in data buffers. Only checked slot offsets
// enter instructions. No external code, labels, relocations or calls.
class Encoder {
    using Byte = std::uint8_t;
    static constexpr Index maxBytes = 16u * 1024u * 1024u;
    const Index lanes_;
    const bool fused_;
    const Program& p_;
    std::vector<Byte> code_;

    // First two pointer arguments under the Windows and System V ABIs.
#if defined(_WIN32)
    static constexpr Byte values = 1, adjoints = 2; // (E/R)CX and (E/R)DX
#else
    static constexpr Byte values = 7, adjoints = 6; // RDI and RSI
#endif
    static constexpr Byte plus = 0x58, minus = 0x5c, times = 0x59, divide = 0x5e;
    static constexpr Byte root = 0x51, bitXor = 0x57;

    void emit(Byte b) {
        if (code_.size() == maxBytes) throw std::length_error("JIT code budget exceeded");
        code_.push_back(b);
    }

    // VEX.vvvv and EVEX.vvvv encode the complemented first source. The
    // reserved field on moves and square roots must remain all ones.
    void prefix(Byte opcode, Byte left = 0) {
        const auto source = static_cast<Byte>(0xfd ^ (left << 3));
        if (lanes_ == 2) { emit(0x66); emit(0x0f); }
        else if (lanes_ == 4) { emit(0xc5); emit(source); }
        else {
            // VPXORD supplies sign-bit XOR with AVX-512F alone.
            emit(0x62); emit(0xf1);
            emit(opcode == bitXor ? static_cast<Byte>(source & 0x7f) : source);
            emit(0x48);
            if (opcode == bitXor) opcode = 0xef;
        }
        emit(opcode);
    }

    void memory(Byte opcode, Byte reg, Byte base, Index slot, Byte left = 0) {
        // Neither ABI uses a base that needs a SIB byte or mandatory
        // displacement. All EVEX memory operations here use a full vector
        // tuple, so their signed disp8 counts 64-byte slots instead of bytes.
        prefix(opcode, left);
        const auto address = static_cast<Byte>((reg << 3) | base);
        const auto bytes = static_cast<std::uint32_t>(slot * lanes_ * sizeof(double));
        const Index shortDisp = lanes_ == 8 ? slot : bytes;
        if (slot == 0) {
            emit(address);
        } else if (shortDisp <= 127) {
            emit(static_cast<Byte>(0x40 | address));
            emit(static_cast<Byte>(shortDisp));
        } else {
            emit(static_cast<Byte>(0x80 | address));
            for (int shift = 0; shift < 32; shift += 8)
                emit(static_cast<Byte>(bytes >> shift));
        }
    }

    // At compile time, remember which workspace slots are still in
    // registers. A zero base marks a free register or an unnamed temporary.
    // Every result is stored immediately, so eviction never requires a spill.
    struct Resident {
        Index slot = 0;
        Index age = 0;
        Byte base = 0;
    };
    static constexpr Byte count = 6;
    std::array<Resident, count> cache_{};
    Index tick_ = 0;

    Byte find(Byte base, Index slot) {
        for (Byte r = 0; r < count; ++r) {
            if (cache_[r].base == base && cache_[r].slot == slot) {
                cache_[r].age = ++tick_;
                return r;
            }
        }
        return count;
    }

    Byte victim(Byte pinned = count, Byte keep = count) const {
        Byte oldest = count;
        for (Byte r = 0; r < count; ++r)
            if (r != pinned && r != keep && (oldest == count || cache_[r].age < cache_[oldest].age))
                oldest = r;
        return oldest;
    }

    Byte read(Byte base, Index slot, Byte pinned = count, Byte keep = count) {
        auto r = find(base, slot);
        if (r == count) {
            r = victim(pinned, keep);
            memory(0x10, r, base, slot);
            cache_[r] = {slot, ++tick_, base};
        }
        return r;
    }

    void store(Byte reg, Byte base, Index slot) {
        // An adjoint can be updated repeatedly. The old copy is now stale.
        if (base == adjoints) {
            const auto prior = find(base, slot);
            if (prior != count) cache_[prior] = {};
        }
        memory(0x11, reg, base, slot);
        cache_[reg] = {slot, ++tick_, base};
    }

    void registers(Byte opcode, Byte dest, Byte rhs, Byte left = 0) {
        prefix(opcode, left);
        emit(static_cast<Byte>(0xc0 | (dest << 3) | rhs));
    }

    Byte apply(Byte opcode, Byte left, Byte base, Index slot, Byte keep = count) {
        // Legacy SSE2 arithmetic requires aligned memory and overwrites
        // the left input. Load a missing right input with MOVUPD and never
        // evict the left register while doing so. AVX can use memory directly.
        const auto right = lanes_ == 2 ? read(base, slot, left, keep) : find(base, slot);
        const auto dest = lanes_ == 2 || !cache_[left].base ? left : victim(keep);
        if (right == count) memory(opcode, dest, base, slot, left);
        else registers(opcode, dest, right, left);
        cache_[dest] = {};
        return dest;
    }

    // VFMADD231PD encodes accumulator += x * y with one rounding.
    // Only an explicit fused node may use it. Every operand is in a
    // volatile vector register, including repeated uses of the same slot.
    Byte fused(Byte sum, Byte x, Byte y) {
        const auto source = static_cast<Byte>(0xfd ^ (x << 3));
        if (lanes_ == 4) {
            emit(0xc4); emit(0xe2); emit(source);
        } else {
            emit(0x62); emit(0xf2); emit(source); emit(0x48);
        }
        emit(0xb8);
        emit(static_cast<Byte>(0xc0 | (sum << 3) | y));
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
        return apply(plus, twice, adjoints, p_.nodes.size());
    }

    void prologue() {
        // Align each indirect-call target. Include the CET landing instruction.
        while (code_.size() % 16) emit(0x90);
        emit(0xf3); emit(0x0f); emit(0x1e);
#if defined(_M_IX86) || defined(__i386__)
        emit(0xfb);
        // Win32 cdecl stack arguments into caller-saved ECX and EDX.
        emit(0x8b); emit(0x4c); emit(0x24); emit(0x04);
        emit(0x8b); emit(0x54); emit(0x24); emit(0x08);
#else
        emit(0xfa);
#endif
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

    void forward(Index i) {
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
        const auto left = read(values, n.a);
        Byte result;
        switch (n.op) {
        case Op::unary: result = apply(bitXor, left, values, p_.nodes.size()); break;
        case Op::add: result = apply(plus, left, values, n.b); break;
        case Op::sub: result = apply(minus, left, values, n.b); break;
        case Op::mul: result = apply(times, left, values, n.b); break;
        case Op::div: result = apply(divide, left, values, n.b); break;
        default: throw std::logic_error("Invalid native operation");
        }
        store(result, values, i);
    }

    // A tangent and a pullback use the same local derivative. The forward
    // sweep guards scaled exponentials and zero roots for both consumers.
    Byte unaryDerivative(Index i, Byte base, Index slot) {
        const auto& n = p_.nodes[i];
        if (n.unary == Unary::exp) return apply(times, read(base, slot), values, i);
        if (n.unary == Unary::log) return apply(divide, read(base, slot), values, n.a);

        // Form the denominator or multiplier first. Pin this temporary
        // when loading the seed, including on two-operand SSE2 targets.
        const auto one = p_.nodes.size();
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
        return seed;
    }

    void reverse(Index i, Index offset = 0) {
        const auto& n = p_.nodes[i];
        if (!n.active || ((n.op == Op::sub || n.op == Op::div) && n.a == n.b)) return;
        auto scaled = [&](Index dest, Byte opcode, Index factor) {
            const auto term = apply(opcode, read(adjoints, offset + i), values, factor);
            store(apply(plus, term, adjoints, offset + dest), adjoints, offset + dest);
        };
        if (n.op == Op::unary && n.unary != Unary::neg) {
            const auto term = unaryDerivative(i, adjoints, offset + i);
            store(apply(plus, term, adjoints, offset + n.a), adjoints, offset + n.a);
            return;
        }
        if (n.op == Op::div) {
            scaled(n.a, divide, n.b);
            return;
        }

        if (n.op == Op::fused) {
            // Contributions to a repeated addend must be combined before
            // adding the previous adjoint. A separate multiply can overflow.
            const auto updateFactor = [&](Index dest, Index factor) {
                if (!p_.nodes[dest].active) return;
                if (dest != n.c) return scaled(dest, times, factor);
                const auto seed = read(adjoints, offset + i);
                const auto term = fused(seed, seed, read(values, factor, seed));
                store(apply(plus, term, adjoints, offset + dest), adjoints, offset + dest);
            };
            if (n.a == n.c && n.b == n.c) {
                const auto term = apply(times, triplePartial(n.a), adjoints, offset + i);
                store(apply(plus, term, adjoints, offset + n.a), adjoints, offset + n.a);
                return;
            }
            updateFactor(n.a, n.b);
            updateFactor(n.b, n.a);
            if (n.a != n.c && n.b != n.c && p_.nodes[n.c].active) {
                const auto old = read(adjoints, offset + n.c);
                store(apply(plus, old, adjoints, offset + i), adjoints, offset + n.c);
            }
            return;
        }
        auto update = [&](Index dest, Index factor, bool subtract) {
            if (!p_.nodes[dest].active) return;
            if (n.op == Op::mul) scaled(dest, times, factor);
            else {
                const auto old = read(adjoints, offset + dest);
                store(apply(subtract ? minus : plus, old, adjoints, offset + i), adjoints, offset + dest);
            }
        };
        update(n.a, n.b, n.op == Op::unary);
        if (n.op != Op::unary) update(n.b, n.a, n.op == Op::sub);
    }

    // The second half of each packed buffer follows the extra sign/unit
    // slot. All four sweeps therefore use the same two-pointer calling convention.
    void tangent(Index i) {
        const auto& n = p_.nodes[i];
        if (!n.active) return; // Passive tangent slots stay zero.
        const Index offset = p_.nodes.size() + 1;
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
            case Op::unary: result = apply(bitXor, left, values, p_.nodes.size()); break;
            default: throw std::logic_error("Invalid native tangent operation");
            }
        }
        store(result, values, offset + i);
    }

    void curvature(Index i) {
        const Index offset = p_.nodes.size() + 1;
        // First differentiate the incoming adjoint. Then differentiate
        // the local partial in the same accumulation order as scalar replay.
        reverse(i, offset);
        const auto& n = p_.nodes[i];
        if ((n.op != Op::mul && n.op != Op::fused) ||
            !p_.nodes[n.a].active || !p_.nodes[n.b].active) return;
        auto update = [&](Index dest, Index factor) {
            const auto term = apply(times, read(adjoints, i), values, offset + factor);
            store(apply(plus, term, adjoints, offset + dest), adjoints, offset + dest);
        };
        update(n.a, n.b);
        update(n.b, n.a);
    }

    void spans(std::vector<Span>& out, Sweep sweep) {
        const bool backwards = sweep == Sweep::reverse || sweep == Sweep::curvature;
        for (Index i = p_.inputs; i < p_.nodes.size();) {
            if (!supported(p_.nodes[i], sweep)) { ++i; continue; }
            const Index first = i;
            while (i < p_.nodes.size() && supported(p_.nodes[i], sweep)) ++i;
            const Index start = code_.size();
            prologue();
            const Index offset = (start + 15u) & ~Index{15};
            const Index body = code_.size();
            // Each region is called independently, with no live registers
            // promised by either calling convention.
            cache_ = {};
            tick_ = 0;
            if (backwards) {
                for (Index k = i; k-- > first;) {
                    if (sweep == Sweep::reverse) reverse(k);
                    else curvature(k);
                }
            } else {
                for (Index k = first; k < i; ++k) {
                    if (sweep == Sweep::forward) forward(k);
                    else tangent(k);
                }
            }
            if (body == code_.size()) {
                code_.resize(start);
                continue;
            }
            if (lanes_ != 2) { emit(0xc5); emit(0xf8); emit(0x77); } // VZEROUPPER
            emit(0xc3); // RET
            out.push_back({first, i, offset, nullptr});
        }
        if (backwards) std::reverse(out.begin(), out.end());
    }

public:
    Encoder(const Program& program, Index lanes)
        : lanes_(lanes), fused_(lanes == 8 || (lanes == 4 && cpuFeatures().avx2Fma)),
          p_(program) {}

    std::shared_ptr<const NativePlan> build(Sweeps sweeps) {
        const bool tangents = sweeps != Sweeps::firstOrder;
        if (lanes_ != 2 && lanes_ != 4 && lanes_ != 8) return {};
        // The last addressable slot is N for ordinary plans, 2*N for tangent code.
        // Divide before multiplying so the bound is also safe on Win32.
        if (p_.nodes.size() > (std::numeric_limits<std::int32_t>::max)() /
                              (lanes_ * sizeof(double)) / (tangents ? 2u : 1u)) return {};
        code_.resize(16, 0); // Keep the first entry away from the page boundary.
        auto plan = std::make_shared<NativePlan>();
        spans(plan->forward, Sweep::forward);
        if (sweeps != Sweeps::jvp) spans(plan->reverse, Sweep::reverse);
        if (tangents) spans(plan->tangent, Sweep::tangent);
        if (sweeps == Sweeps::hvp) spans(plan->curvature, Sweep::curvature);
        if (plan->forward.empty() && plan->reverse.empty() && plan->tangent.empty()) return {};
        for (Index i = p_.inputs; i < p_.nodes.size(); ++i) {
            const auto& n = p_.nodes[i];
            if (n.active && n.op == Op::unary && n.unary == Unary::sqrt)
                plan->roots.push_back(i);
        }
        plan->storage = std::make_shared<CodeMemory>(code_);
        const auto* base = plan->storage->data();
        if (!base) return {};
        plan->bytes = code_.size();
        for (auto* ranges : {&plan->forward, &plan->reverse, &plan->tangent, &plan->curvature}) {
            if (!tangents && ranges == &plan->tangent) continue;
            if (sweeps != Sweeps::hvp && ranges == &plan->curvature) continue;
            if (sweeps == Sweeps::jvp && ranges == &plan->reverse) continue;
            for (auto& range : *ranges)
                range.run = reinterpret_cast<Region>(
                    reinterpret_cast<std::uintptr_t>(base + range.offset));
            ranges->push_back({p_.nodes.size(), 0, 0, nullptr}); // sentinel
        }
        return plan;
    }
};

} // namespace

std::shared_ptr<const NativePlan> compileNative(const Program& program, Index lanes, Sweeps sweeps) {
    try {
        return Encoder(program, lanes).build(sweeps);
    } catch (const std::bad_alloc&) {
        return {}; // Optional temporary storage, especially on 32-bit hosts.
    } catch (const std::length_error&) {
        return {}; // Code budget exceeded. Retain the selected interpreter.
    }
}

} // namespace adjointforge::detail
