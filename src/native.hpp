#pragma once

#include "reverse_slots.hpp"
#include <array>
#include <memory>

namespace adjointforge::detail {

#if defined(_WIN32) && (defined(_M_IX86) || defined(__i386__))
using Region = void (__cdecl *)(double*, double*);
#else
using Region = void (*)(double*, double*);
#endif

struct Span {
    // Node and code offsets fit in 32 bits by the encoder displacement
    // and image limits. Keep both check ranges inside 32 bytes on x64.
    std::uint32_t begin, end, offset;
    std::uint32_t retained, temporaries;
    std::uint16_t retainedCount = 0, temporaryCount = 0;
    Region run;

    Span(Index first, Index last, Index pos, Region fn) noexcept
        : begin(static_cast<std::uint32_t>(first)), end(static_cast<std::uint32_t>(last)),
          offset(static_cast<std::uint32_t>(pos)), retained(begin), temporaries(0), run(fn) {}

    template<class Check>
    void checkRanges(Check check) const {
        // Only compact spans are limited to 256 nodes. Direct ranges
        // use their full 32-bit endpoints.
        if (!retainedCount && !temporaryCount) check(begin, end - begin);
        else {
            check(retained, retainedCount);
            check(temporaries, temporaryCount);
        }
    }
};

class CodeMemory;
// In a compact region, independent exponentials can share one transition
// from native arithmetic to library math and back. Slots are physical.
struct ExpBatch {
    static constexpr Index minimum = 4, capacity = 8;
    struct Pair { std::uint32_t argument, result; };
    std::array<Pair, capacity> slots{};
    std::uint32_t begin = 0, count = 0, offset = 0;
    Region finish = nullptr;
};

struct NativePlan {
    std::shared_ptr<const CodeMemory> storage;
    std::vector<Span> forward, reverse, tangent, curvature;
    std::vector<Index> roots; // Active square roots requiring a zero check before native derivatives.
    std::vector<ExpBatch> exponentials;
    Index bytes = 0;
};

enum class Sweeps { firstOrder, hvp, jvp };
// A conservative early exit. A false result still requires the encoder's
// exact limit checks. Internal so tests can also check small byte budgets.
bool exceedsArithmeticBudget(const Program&, Index lanes, Sweeps, Index bytes,
                             const ReverseSlots* compact = nullptr) noexcept;
std::shared_ptr<const NativePlan> compileNative(const Program& p, Index lanes,
                                                Sweeps sweeps = Sweeps::firstOrder,
                                                const ReverseSlots* slots = nullptr);

} // namespace adjointforge::detail
