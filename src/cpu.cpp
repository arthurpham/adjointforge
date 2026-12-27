#include "cpu.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64EC)
#include <intrin.h>
#include <immintrin.h>
#elif defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(_WIN32) && (defined(_M_IX86) || defined(__i386__))
#include <windows.h>
#endif

namespace adjointforge::detail {
namespace {
constexpr unsigned xsaveAvx = (1u << 26) | (1u << 27) | (1u << 28); // XSAVE, OSXSAVE, AVX
constexpr bool has(unsigned bits, unsigned mask) noexcept { return (bits & mask) == mask; }

CpuRegisters readCpu() noexcept {
    CpuRegisters r;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64EC)
    int regs[4];
    __cpuid(regs, 0);
    const int highest = regs[0];
    if (highest < 1) return r;
    __cpuid(regs, 1);
    r.leaf1Ecx = static_cast<unsigned>(regs[2]);
    r.leaf1Edx = static_cast<unsigned>(regs[3]);
    if (highest >= 7) {
        __cpuidex(regs, 7, 0);
        r.leaf7Ebx = static_cast<unsigned>(regs[1]);
    }
    __cpuid(regs, static_cast<int>(0x80000000u));
    if (static_cast<unsigned>(regs[0]) >= 0x80000001u) {
        __cpuid(regs, static_cast<int>(0x80000001u));
        r.extended1Ecx = static_cast<unsigned>(regs[2]);
    }
    if (has(r.leaf1Ecx, xsaveAvx)) r.xcr0Low = static_cast<unsigned>(_xgetbv(0));
#elif (defined(__i386__) || defined(__x86_64__)) && !defined(_M_ARM64EC)
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &r.leaf1Ecx, &r.leaf1Edx)) return r;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) r.leaf7Ebx = b;
    if (has(r.leaf1Ecx, xsaveAvx)) {
        // Keep this translation unit at the baseline ISA. XGETBV is safe
        // only after CPUID has confirmed that the OS enabled XSAVE.
        __asm__ volatile ("xgetbv" : "=a"(r.xcr0Low), "=d"(d) : "c"(0u));
    }
#endif
#if defined(_WIN32) && (defined(_M_IX86) || defined(__i386__))
    if (!IsProcessorFeaturePresent(PF_XMMI64_INSTRUCTIONS_AVAILABLE)) return {};
#endif
    return r;
}
} // namespace

CpuFeatures decodeCpu(CpuRegisters r) noexcept {
    const bool sse2 = has(r.leaf1Edx, 1u << 26);
    // XCR0 bits 1 and 2 enable XMM and YMM state. AVX-512 additionally
    // needs opmask, upper ZMM halves and the high 16 ZMM registers.
    bool avx2 = sse2 && has(r.leaf1Ecx, xsaveAvx) && has(r.xcr0Low, 0x06u)
                && has(r.leaf7Ebx, 1u << 5);
    unsigned required512 = 1u << 16; // AVX-512F
#if defined(_MSC_VER)
    // /arch:AVX2 can also select FMA, BMI1/2 and LZCNT. /arch:AVX512
    // enables DQ, CD, BW and VL in addition to the foundation instructions.
    avx2 = avx2 && has(r.leaf1Ecx, 1u << 12) && has(r.leaf7Ebx, (1u << 3) | (1u << 8))
                && has(r.extended1Ecx, 1u << 5);
    required512 |= (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
#endif
    return {sse2, avx2, avx2 && has(r.xcr0Low, 0xe6u) && has(r.leaf7Ebx, required512),
            avx2 && has(r.leaf1Ecx, 1u << 12)};
}

CpuFeatures cpuFeatures() noexcept {
    static const CpuFeatures features = decodeCpu(readCpu());
    return features;
}

} // namespace adjointforge::detail
