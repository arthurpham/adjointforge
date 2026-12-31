#include "kernel.hpp"
#include <immintrin.h>
#include <limits>

namespace adjointforge::detail {
namespace {
struct Avx512Ops {
    using Vec = __m512d;
    static constexpr std::size_t width = 8;

    static void transpose(Vec (&v)[width]) {
        // Pair adjacent rows, then combine 128-bit groups from four
        // and finally eight rows. Only AVX-512F instructions are needed.
        Vec pairs[8], groups[8];
        for (Index i = 0; i < 8; i += 2) {
            pairs[i] = _mm512_maskz_unpacklo_pd(0xff, v[i], v[i + 1]);
            pairs[i + 1] = _mm512_maskz_unpackhi_pd(0xff, v[i], v[i + 1]);
        }
        for (Index base : {0u, 4u}) {
            for (Index k = base; k < base + 2; ++k) {
                groups[k] = _mm512_maskz_shuffle_f64x2(0xff, pairs[k], pairs[k + 2], 0x88);
                groups[k + 2] = _mm512_maskz_shuffle_f64x2(0xff, pairs[k], pairs[k + 2], 0xdd);
            }
        }
        for (Index k = 0; k < 4; ++k) {
            v[k] = _mm512_maskz_shuffle_f64x2(0xff, groups[k], groups[k + 4], 0x88);
            v[k + 4] = _mm512_maskz_shuffle_f64x2(0xff, groups[k], groups[k + 4], 0xdd);
        }
    }

    static Vec load(const double* p) { return _mm512_loadu_pd(p); }
    static void store(double* p, Vec x) { _mm512_storeu_pd(p, x); }
    static Vec splat(double x) { return _mm512_set1_pd(x); }
    static Vec add(Vec x, Vec y) { return _mm512_add_pd(x, y); }
    static Vec sub(Vec x, Vec y) { return _mm512_sub_pd(x, y); }
    static Vec mul(Vec x, Vec y) { return _mm512_mul_pd(x, y); }
    static Vec div(Vec x, Vec y) { return _mm512_div_pd(x, y); }
    // Integer bitwise operations only require AVX-512F, unlike xor_pd and and_pd.
    static Vec neg(Vec x) {
        const auto sign = _mm512_castpd_si512(splat(-0.0));
        return _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(x), sign));
    }
    static constexpr bool hasFma() { return true; } // Part of AVX-512F.
    static Vec fused(Vec x, Vec y, Vec z) { return _mm512_fmadd_pd(x, y, z); }
    // Reduce a positive normal into [sqrt(1/2), sqrt(2)) and a base-2 exponent.
    static Vec logParts(Vec x, Vec& exponent) {
        const auto bits = _mm512_castpd_si512(x);
        const auto one = _mm512_set1_epi64(0x3ff0000000000000LL);
        const auto shift = _mm512_set1_epi64(0x3ff0000000000000LL - 0x3fe6a09e667f3bcdLL);
        const auto field = _mm512_and_si512(_mm512_add_epi64(bits, shift), _mm512_set1_epi64(0x7ff0000000000000LL));
        const auto k = _mm512_maskz_srli_epi64(0xff, field, 52);
        const auto encoded = _mm512_or_si512(k, _mm512_set1_epi64(0x4330000000000000LL));
        exponent = sub(_mm512_castsi512_pd(encoded), splat(0x1p52 + 1023.0));
        return _mm512_castsi512_pd(_mm512_add_epi64(_mm512_sub_epi64(bits, field), one));
    }

    static Vec expScale(Vec rounded) {
        const auto bits = _mm512_castpd_si512(rounded);
        const auto biased = _mm512_add_epi64(bits, _mm512_set1_epi64(1023));
        return _mm512_castsi512_pd(_mm512_maskz_slli_epi64(0xff, biased, 52));
    }
    static Vec root(Vec x) { return _mm512_maskz_sqrt_pd(0xff, x); }

    static __mmask8 mask(Comparison op, Vec x, Vec y) {
        switch (op) {
        case Comparison::lt: return _mm512_cmp_pd_mask(x, y, _CMP_LT_OQ);
        case Comparison::le: return _mm512_cmp_pd_mask(x, y, _CMP_LE_OQ);
        case Comparison::eq: return _mm512_cmp_pd_mask(x, y, _CMP_EQ_OQ);
        case Comparison::ne: return _mm512_cmp_pd_mask(x, y, _CMP_NEQ_UQ);
        case Comparison::gt: return _mm512_cmp_pd_mask(x, y, _CMP_GT_OQ);
        case Comparison::ge: return _mm512_cmp_pd_mask(x, y, _CMP_GE_OQ);
        }
        throw std::logic_error("Unknown comparison");
    }

    static bool all(Comparison op, Vec x, Vec y) {
        return mask(op, x, y) == 0xff;
    }
    static Vec compare(Comparison op, Vec x, Vec y) {
        return _mm512_maskz_mov_pd(mask(op, x, y), splat(1.0));
    }
    static Vec select(Vec condition, Vec yes, Vec no) {
        const auto take = _mm512_cmp_pd_mask(condition, _mm512_setzero_pd(), _CMP_NEQ_UQ);
        return _mm512_mask_blend_pd(take, no, yes);
    }
    static bool finiteFour(const double* p) {
        const auto mask = _mm512_set1_epi64(0x7ff0000000000000LL);
        const auto field = [&](Index j) {
            return _mm512_and_si512(_mm512_castpd_si512(load(p + j*width)), mask);
        };
        // An infinity or NaN has the largest possible exponent.
        const auto left = _mm512_maskz_max_epu64(0xff, field(0), field(1));
        const auto right = _mm512_maskz_max_epu64(0xff, field(2), field(3));
        return !_mm512_cmpeq_epi64_mask(_mm512_maskz_max_epu64(0xff, left, right), mask);
    }
    static bool finite(Vec x) {
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const auto exponent = _mm512_castpd_si512(splat(infinity));
        const auto bits = _mm512_and_si512(_mm512_castpd_si512(x), exponent);
        return _mm512_cmpeq_epi64_mask(bits, exponent) == 0;
    }
    static Vec magnitude(Vec x) {
        const auto sign = _mm512_castpd_si512(splat(-0.0));
        return _mm512_castsi512_pd(_mm512_andnot_si512(sign, _mm512_castpd_si512(x)));
    }
    static bool allZero(Vec x) {
        return _mm512_cmp_pd_mask(x, _mm512_setzero_pd(), _CMP_EQ_OQ) == 0xff;
    }
    static bool normal(Vec x) {
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const auto exponent = _mm512_castpd_si512(splat(infinity));
        const auto bits = _mm512_and_si512(_mm512_castpd_si512(x), exponent);
        return (_mm512_cmpeq_epi64_mask(bits, _mm512_setzero_si512()) |
                _mm512_cmpeq_epi64_mask(bits, exponent)) == 0;
    }
    static bool anyZero(Vec x) {
        return _mm512_cmp_pd_mask(x, _mm512_setzero_pd(), _CMP_EQ_OQ) != 0;
    }
};
} // namespace

void runAvx512(const Block& block) { runBlock<Avx512Ops>(block); }
} // namespace adjointforge::detail
