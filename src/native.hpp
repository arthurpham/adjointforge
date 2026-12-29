#pragma once

#include "reverse_slots.hpp"
#include <memory>

namespace adjointforge::detail {

#if defined(_WIN32) && (defined(_M_IX86) || defined(__i386__))
using Region = void (__cdecl *)(double*, double*);
#else
using Region = void (*)(double*, double*);
#endif

struct Span {
    Index begin, end; // half-open node range
    Index offset;
    Region run;
};

class CodeMemory;
struct NativePlan {
    std::shared_ptr<const CodeMemory> storage;
    std::vector<Span> forward, reverse, tangent, curvature;
    std::vector<Index> roots; // Active square roots requiring a zero check before native derivatives.
    Index bytes = 0;
};

enum class Sweeps { firstOrder, hvp, jvp };
// A conservative early exit. A false result still requires the encoder's
// exact limit checks. Internal so tests can also check small byte budgets.
bool exceedsArithmeticBudget(const Program&, Index lanes, Sweeps, Index bytes) noexcept;
std::shared_ptr<const NativePlan> compileNative(const Program& p, Index lanes,
                                                Sweeps sweeps = Sweeps::firstOrder,
                                                const ReverseSlots* slots = nullptr);

} // namespace adjointforge::detail
