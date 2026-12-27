#include "native.hpp"
#include "jit_memory.hpp"
#include <algorithm>
#include <limits>
#include <new>

namespace adjointforge::detail {
namespace {

// Small, closed instruction set for arithmetic on packed double workspaces.
// The generated leaf functions use only volatile vector registers 0 and 1.
// Inputs, literals and signs stay in data buffers. Only checked slot offsets
// enter instructions. No external code, labels, relocations or calls.
class Encoder {
    using Byte = std::uint8_t;
    static constexpr Index maxBytes = 16u * 1024u * 1024u;
    const Index lanes_;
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

    // Packed double move or arithmetic instruction. Register 0 is also the
    // left operand for non-destructive VEX and EVEX encodings.
    void prefix(Byte opcode) {
        if (lanes_ == 2) { emit(0x66); emit(0x0f); }
        else if (lanes_ == 4) { emit(0xc5); emit(0xfd); }
        else {
            // VPXORD supplies sign-bit XOR with AVX-512F alone.
            emit(0x62); emit(0xf1); emit(opcode == bitXor ? 0x7d : 0xfd); emit(0x48);
            if (opcode == bitXor) opcode = 0xef;
        }
        emit(opcode);
    }

    void memory(Byte opcode, Byte reg, Byte base, Index slot) {
        // Neither ABI uses a base that needs a SIB byte or mandatory
        // displacement. All EVEX memory operations here use a full vector
        // tuple, so their signed disp8 counts 64-byte slots instead of bytes.
        prefix(opcode);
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

    void load(Byte reg, Byte base, Index slot) { memory(0x10, reg, base, slot); }
    void store(Byte base, Index slot) { memory(0x11, 0, base, slot); }

    void registers(Byte opcode, Byte rhs) {
        prefix(opcode);
        emit(static_cast<Byte>(0xc0 | rhs));
    }

    void apply(Byte opcode, Byte base, Index slot) {
        // Legacy SSE2 arithmetic requires aligned memory. Keep MOVUPD for
        // arbitrary workspace addresses. VEX/EVEX can consume them directly.
        if (lanes_ == 2) {
            load(1, base, slot);
            registers(opcode, 1);
        } else {
            memory(opcode, 0, base, slot);
        }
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

    bool supported(const Node& n, bool reverse) const noexcept {
        switch (n.op) {
        case Op::constant: // Preloaded during workspace preparation.
        case Op::add:
        case Op::sub:
        case Op::mul: return true;
        case Op::div: return !reverse || n.a == n.b || !p_.nodes[n.b].active;
        case Op::unary:
            return n.unary == Unary::neg ||
                   (reverse ? n.unary == Unary::log || n.unary == Unary::exp
                            : n.unary == Unary::sqrt);
        default: return false;
        }
    }

    void forward(Index i, Index& cached) {
        const auto& n = p_.nodes[i];
        if (n.op == Op::constant) return;
        const bool sqrtNode = n.op == Op::unary && n.unary == Unary::sqrt;
        if (sqrtNode && lanes_ != 2 && cached != n.a) {
            memory(root, 0, values, n.a);
        } else {
            if (cached != n.a) load(0, values, n.a);
            auto arithmetic = [&](Byte opcode) {
                if (n.a == n.b) registers(opcode, 0);
                else apply(opcode, values, n.b);
            };
            switch (n.op) {
            case Op::unary:
                if (sqrtNode) registers(root, 0);
                else apply(bitXor, values, p_.nodes.size()); // extra slot holds -0.0
                break;
            case Op::add: arithmetic(plus); break;
            case Op::sub: arithmetic(minus); break;
            case Op::mul: arithmetic(times); break;
            case Op::div: arithmetic(divide); break;
            default: throw std::logic_error("Invalid native operation");
            }
        }
        store(values, i);
        cached = i;
    }

    void reverse(Index i) {
        const auto& n = p_.nodes[i];
        if (!n.active || ((n.op == Op::sub || n.op == Op::div) && n.a == n.b)) return;
        if (n.op == Op::unary && n.unary == Unary::exp) {
            // The forward sweep guards the normal-range shortcut for this
            // block. Reuse its exponential value for the pullback.
            load(0, adjoints, i);
            apply(times, values, i);
            apply(plus, adjoints, n.a);
            store(adjoints, n.a);
            return;
        }
        if (n.op == Op::div || (n.op == Op::unary && n.unary == Unary::log)) {
            // Division by a passive operand and log both need just one
            // update. The checked forward sweep already validated the divisor.
            load(0, adjoints, i);
            apply(divide, values, n.op == Op::div ? n.b : n.a);
            apply(plus, adjoints, n.a);
            store(adjoints, n.a);
            return;
        }
        auto update = [&](Index dest, Index factor, bool subtract) {
            if (!p_.nodes[dest].active) return;
            if (n.op == Op::mul) {
                load(0, adjoints, i);
                apply(times, values, factor);
                apply(plus, adjoints, dest);
            } else {
                load(0, adjoints, dest);
                apply(subtract ? minus : plus, adjoints, i);
            }
            store(adjoints, dest);
        };
        update(n.a, n.b, n.op == Op::unary);
        if (n.op != Op::unary) update(n.b, n.a, n.op == Op::sub);
    }

    void spans(std::vector<Span>& out, bool backwards) {
        for (Index i = p_.inputs; i < p_.nodes.size();) {
            if (!supported(p_.nodes[i], backwards)) { ++i; continue; }
            const Index first = i;
            while (i < p_.nodes.size() && supported(p_.nodes[i], backwards)) ++i;
            const Index start = code_.size();
            prologue();
            const Index offset = (start + 15u) & ~Index{15};
            const Index body = code_.size();
            if (backwards) {
                for (Index k = i; k-- > first;) reverse(k);
            } else {
                Index cache = p_.nodes.size();
                for (Index k = first; k < i; ++k) forward(k, cache);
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
    Encoder(const Program& program, Index lanes) : lanes_(lanes), p_(program) {}

    std::shared_ptr<const NativePlan> build() {
        if (lanes_ != 2 && lanes_ != 4 && lanes_ != 8) return {};
        // This bound includes the extra sign slot used by negation.
        if (p_.nodes.size() > (std::numeric_limits<std::int32_t>::max)() /
                              (lanes_ * sizeof(double))) return {};
        code_.resize(16, 0); // Keep the first entry away from the page boundary.
        auto plan = std::make_shared<NativePlan>();
        spans(plan->forward, false);
        if (plan->forward.empty()) return {};
        spans(plan->reverse, true);
        plan->storage = std::make_shared<CodeMemory>(code_);
        const auto* base = plan->storage->data();
        if (!base) return {};
        plan->bytes = code_.size();
        for (auto* ranges : {&plan->forward, &plan->reverse}) {
            for (auto& range : *ranges)
                range.run = reinterpret_cast<Region>(
                    reinterpret_cast<std::uintptr_t>(base + range.offset));
            ranges->push_back({p_.nodes.size(), 0, 0, nullptr}); // sentinel
        }
        return plan;
    }
};

} // namespace

std::shared_ptr<const NativePlan> compileNative(const Program& program, Index lanes) {
    try {
        return Encoder(program, lanes).build();
    } catch (const std::bad_alloc&) {
        return {}; // Optional temporary storage, especially on 32-bit hosts.
    } catch (const std::length_error&) {
        return {}; // Code budget exceeded. Retain the selected interpreter.
    }
}

} // namespace adjointforge::detail
