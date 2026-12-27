#pragma once

namespace adjointforge::detail {

struct CpuFeatures {
    bool sse2, avx2, avx512, avx2Fma;
};

CpuFeatures cpuFeatures() noexcept;

// Internal inputs for testing dispatch without executing unsupported instructions.
// Absent CPUID leaves and unavailable XCR0 state are represented by zero.
struct CpuRegisters {
    unsigned leaf1Ecx = 0;
    unsigned leaf1Edx = 0;
    unsigned leaf7Ebx = 0;
    unsigned extended1Ecx = 0;
    unsigned xcr0Low = 0;
};

CpuFeatures decodeCpu(CpuRegisters registers) noexcept;

} // namespace adjointforge::detail
