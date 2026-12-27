#include "cpu.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using namespace adjointforge::detail;

void verify(CpuRegisters r, bool sse2, bool avx2, bool avx512) {
    const auto f = decodeCpu(r);
    if (f.avx2Fma != (avx2 && (r.leaf1Ecx & (1u << 12)) != 0))
        throw std::runtime_error("FMA requires hardware support and enabled AVX state");
    if (f.sse2 != sse2 || f.avx2 != avx2 || f.avx512 != avx512)
        throw std::runtime_error("Incorrect CPU or OS capability check");
}
} // namespace

int main() {
    verify({}, false, false, false);
    CpuRegisters all{~0u, ~0u, ~0u, ~0u, 0xe7u};
    verify(all, true, true, true);
    auto r = all;
    r.leaf1Ecx &= ~(1u << 12);
#ifndef _MSC_VER
    // AVX2 can be available independently of FMA on this build.
    verify(r, true, true, true);
#else
    verify(r, true, false, false);
#endif
    r = all;
    r.leaf1Edx &= ~(1u << 26);
    verify(r, false, false, false);
    for (unsigned bit : {26u, 27u, 28u}) {
        r = all;
        r.leaf1Ecx &= ~(1u << bit);
        verify(r, true, false, false);
    }
    for (unsigned bit : {1u, 2u, 5u, 6u, 7u}) {
        r = all;
        r.xcr0Low &= ~(1u << bit);
        verify(r, true, bit >= 5, false);
    }
    r = all;
    r.leaf7Ebx &= ~(1u << 5);
    verify(r, true, false, false);
    r = all;
    r.leaf7Ebx &= ~(1u << 16);
    verify(r, true, true, false);
#ifdef _MSC_VER
    for (unsigned bit : {17u, 28u, 30u, 31u}) {
        r = all;
        r.leaf7Ebx &= ~(1u << bit);
        verify(r, true, true, false);
    }
    r = all;
    r.extended1Ecx = 0;
    verify(r, true, false, false);
#endif

    const auto f = cpuFeatures();
    std::cout << "SSE2=" << f.sse2 << " AVX2=" << f.avx2 << " AVX512=" << f.avx512
              << " AVX2+FMA=" << f.avx2Fma << '\n';
    return (f.avx512 && !f.avx2) || (f.avx2 && !f.sse2);
}
