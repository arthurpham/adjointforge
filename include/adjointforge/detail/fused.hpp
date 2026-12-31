#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace adjointforge::detail {

#if defined(__MINGW32__) && !defined(_UCRT) && defined(__SIZEOF_FLOAT128__) && \
    (defined(__i386__) || defined(__x86_64__))
// The legacy MinGW math library can round the product before the add,
// even when only the product overflows. Two binary64 factors have an
// exact binary128 product. Only the subsequent addition can round.
inline double wideFused(double x, double y, double z) noexcept {
    using Wide = __float128;
    const Wide p = static_cast<Wide>(x) * y;
    Wide sum = p + z;
    // A binary64 midpoint has at most 54 significant bits, leaving
    // 113 - 54 trailing zeros in binary128. Both targets are little-endian.
    // Use TwoSum to recover any lost bits and break a false tie by one
    // binary128 ulp in the direction of the exact result.
    constexpr auto mask = (std::uint64_t{1} << 59) - 1;
    std::uint64_t bits[2];
    static_assert(sizeof bits == sizeof sum, "Expected binary128");
    std::memcpy(bits, &sum, sizeof bits);
    if ((bits[0] & mask) == 0 && sum != 0 && __builtin_isfinite(sum)) {
        const Wide v = sum - p;
        const Wide error = (p - (sum - v)) + (z - v);
        if (error != 0) {
            if ((error > 0) == (sum > 0)) ++bits[0];
            else if (bits[0]-- == 0) --bits[1];
            std::memcpy(&sum, bits, sizeof sum);
        }
    }
    return static_cast<double>(sum);
}

#if defined(__x86_64__)
__attribute__((target("avx,fma")))
inline double hardwareFused(double x, double y, double z) noexcept {
    return __builtin_fma(x, y, z);
}
#endif

inline double fusedMultiplyAdd(double x, double y, double z) noexcept {
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx") && __builtin_cpu_supports("fma"))
        return hardwareFused(x, y, z);
#endif
    return wideFused(x, y, z);
}
#else
inline double fusedMultiplyAdd(double x, double y, double z) noexcept {
    return std::fma(x, y, z);
}
#endif

} // namespace adjointforge::detail
