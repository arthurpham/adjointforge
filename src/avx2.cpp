#include "kernel.hpp"
#include "cpu.hpp"
#include <immintrin.h>
#include <limits>

namespace adjointforge::detail {
namespace {
struct Avx2Ops {
    using Vec = __m256d;
    static constexpr std::size_t width = 4;

    static void transpose(Vec (&v)[width]) {
        const Vec a = _mm256_unpacklo_pd(v[0], v[1]);
        const Vec b = _mm256_unpackhi_pd(v[0], v[1]);
        const Vec c = _mm256_unpacklo_pd(v[2], v[3]);
        const Vec d = _mm256_unpackhi_pd(v[2], v[3]);
        v[0] = _mm256_permute2f128_pd(a, c, 0x20);
        v[1] = _mm256_permute2f128_pd(b, d, 0x20);
        v[2] = _mm256_permute2f128_pd(a, c, 0x31);
        v[3] = _mm256_permute2f128_pd(b, d, 0x31);
    }

    static Vec load(const double* p) { return _mm256_loadu_pd(p); }
    static void store(double* p, Vec x) { _mm256_storeu_pd(p, x); }
    static Vec splat(double x) { return _mm256_set1_pd(x); }
    static Vec add(Vec x, Vec y) { return _mm256_add_pd(x, y); }
    static Vec sub(Vec x, Vec y) { return _mm256_sub_pd(x, y); }
    static Vec mul(Vec x, Vec y) { return _mm256_mul_pd(x, y); }
    static Vec div(Vec x, Vec y) { return _mm256_div_pd(x, y); }
    static Vec neg(Vec x) { return _mm256_xor_pd(x, splat(-0.0)); }
    // GCC and Clang allow AVX2 without FMA. Keep the extra instruction
    // isolated so a processor without FMA can still run the AVX2 kernel.
    static bool hasFma() { return cpuFeatures().avx2Fma; }
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma")))
#endif
    static Vec fused(Vec x, Vec y, Vec z) { return _mm256_fmadd_pd(x, y, z); }
    // Reduce a positive normal into [sqrt(1/2), sqrt(2)) and a base-2 exponent.
    static Vec logParts(Vec x, Vec& exponent) {
        const auto bits = _mm256_castpd_si256(x);
        const auto one = _mm256_set1_epi64x(0x3ff0000000000000LL);
        const auto shift = _mm256_set1_epi64x(0x3ff0000000000000LL - 0x3fe6a09e667f3bcdLL);
        const auto field = _mm256_and_si256(_mm256_add_epi64(bits, shift), _mm256_set1_epi64x(0x7ff0000000000000LL));
        const auto k = _mm256_srli_epi64(field, 52);
        const auto encoded = _mm256_or_si256(k, _mm256_set1_epi64x(0x4330000000000000LL));
        exponent = sub(_mm256_castsi256_pd(encoded), splat(0x1p52 + 1023.0));
        return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_sub_epi64(bits, field), one));
    }

    static Vec expScale(Vec rounded) {
        const auto bits = _mm256_castpd_si256(rounded);
        const auto biased = _mm256_add_epi64(bits, _mm256_set1_epi64x(1023));
        return _mm256_castsi256_pd(_mm256_slli_epi64(biased, 52));
    }
    static Vec root(Vec x) { return _mm256_sqrt_pd(x); }

    static Vec mask(Comparison op, Vec x, Vec y) {
        switch (op) {
        case Comparison::lt: return _mm256_cmp_pd(x, y, _CMP_LT_OQ);
        case Comparison::le: return _mm256_cmp_pd(x, y, _CMP_LE_OQ);
        case Comparison::eq: return _mm256_cmp_pd(x, y, _CMP_EQ_OQ);
        case Comparison::ne: return _mm256_cmp_pd(x, y, _CMP_NEQ_UQ);
        case Comparison::gt: return _mm256_cmp_pd(x, y, _CMP_GT_OQ);
        case Comparison::ge: return _mm256_cmp_pd(x, y, _CMP_GE_OQ);
        }
        throw std::logic_error("Unknown comparison");
    }

    static bool all(Comparison op, Vec x, Vec y) {
        return _mm256_movemask_pd(mask(op, x, y)) == 15;
    }
    static Vec compare(Comparison op, Vec x, Vec y) {
        return _mm256_and_pd(mask(op, x, y), splat(1.0));
    }
    static Vec select(Vec condition, Vec yes, Vec no) {
        const Vec take = _mm256_cmp_pd(condition, _mm256_setzero_pd(), _CMP_NEQ_UQ);
        return _mm256_blendv_pd(no, yes, take);
    }
    static bool finiteFour(const double* p) {
        const auto mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
        const auto field = [&](Index j) {
            return _mm256_and_si256(_mm256_castpd_si256(load(p + j*width)), mask);
        };
        // Masking leaves each exponent wholly in the high 32 bits.
        // Unsigned dword maxima therefore work without a qword maximum.
        const auto left = _mm256_max_epu32(field(0), field(1));
        const auto right = _mm256_max_epu32(field(2), field(3));
        const auto matches = _mm256_cmpeq_epi64(_mm256_max_epu32(left, right), mask);
        return !_mm256_movemask_pd(_mm256_castsi256_pd(matches));
    }
    static bool finite(Vec x) {
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const Vec exponent = splat(infinity);
        const Vec bad = _mm256_cmp_pd(_mm256_and_pd(x, exponent), exponent, _CMP_EQ_OQ);
        return _mm256_movemask_pd(bad) == 0;
    }
    static Vec magnitude(Vec x) { return _mm256_andnot_pd(splat(-0.0), x); }
    static bool allZero(Vec x) {
        return _mm256_movemask_pd(_mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_EQ_OQ)) == 15;
    }
    static bool normal(Vec x) {
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const Vec exponent = splat(infinity);
        const Vec bits = _mm256_and_pd(x, exponent);
        return _mm256_movemask_pd(_mm256_or_pd(_mm256_cmp_pd(bits, _mm256_setzero_pd(), _CMP_EQ_OQ),
                                         _mm256_cmp_pd(bits, exponent, _CMP_EQ_OQ))) == 0;
    }
    static bool anyZero(Vec x) {
        return _mm256_movemask_pd(_mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_EQ_OQ)) != 0;
    }
};
} // namespace

void runAvx2(const Block& block) { runBlock<Avx2Ops>(block); }
} // namespace adjointforge::detail
