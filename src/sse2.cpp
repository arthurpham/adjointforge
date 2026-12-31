#include "kernel.hpp"
#include <emmintrin.h>
#include <limits>

namespace adjointforge::detail {
namespace {
struct Sse2Ops {
    using Vec = __m128d;
    static constexpr std::size_t width = 2;

    static void transpose(Vec (&v)[width]) {
        const Vec a = _mm_unpacklo_pd(v[0], v[1]);
        v[1] = _mm_unpackhi_pd(v[0], v[1]);
        v[0] = a;
    }

    static Vec load(const double* p) { return _mm_loadu_pd(p); }
    static void store(double* p, Vec x) { _mm_storeu_pd(p, x); }
    static Vec splat(double x) { return _mm_set1_pd(x); }
    static Vec add(Vec x, Vec y) { return _mm_add_pd(x, y); }
    static Vec sub(Vec x, Vec y) { return _mm_sub_pd(x, y); }
    static Vec mul(Vec x, Vec y) { return _mm_mul_pd(x, y); }
    static Vec div(Vec x, Vec y) { return _mm_div_pd(x, y); }
    static Vec neg(Vec x) { return _mm_xor_pd(x, splat(-0.0)); }
    // Reduce a positive normal into [sqrt(1/2), sqrt(2)) and a base-2 exponent.
    static Vec logParts(Vec x, Vec& exponent) {
        const auto bits = _mm_castpd_si128(x);
        const auto one = _mm_set1_epi64x(0x3ff0000000000000LL);
        const auto shift = _mm_set1_epi64x(0x3ff0000000000000LL - 0x3fe6a09e667f3bcdLL);
        const auto field = _mm_and_si128(_mm_add_epi64(bits, shift), _mm_set1_epi64x(0x7ff0000000000000LL));
        const auto k = _mm_srli_epi64(field, 52);
        const auto encoded = _mm_or_si128(k, _mm_set1_epi64x(0x4330000000000000LL));
        exponent = sub(_mm_castsi128_pd(encoded), splat(0x1p52 + 1023.0));
        return _mm_castsi128_pd(_mm_add_epi64(_mm_sub_epi64(bits, field), one));
    }

    static Vec expScale(Vec rounded) {
        const auto bits = _mm_castpd_si128(rounded);
        const auto biased = _mm_add_epi64(bits, _mm_set1_epi64x(1023));
        return _mm_castsi128_pd(_mm_slli_epi64(biased, 52));
    }
    static Vec root(Vec x) { return _mm_sqrt_pd(x); }

    static Vec mask(Comparison op, Vec x, Vec y) {
        switch (op) {
        case Comparison::lt: return _mm_cmplt_pd(x, y);
        case Comparison::le: return _mm_cmple_pd(x, y);
        case Comparison::eq: return _mm_cmpeq_pd(x, y);
        case Comparison::ne: return _mm_cmpneq_pd(x, y);
        case Comparison::gt: return _mm_cmpgt_pd(x, y);
        case Comparison::ge: return _mm_cmpge_pd(x, y);
        }
        throw std::logic_error("Unknown comparison");
    }

    static bool all(Comparison op, Vec x, Vec y) {
        return _mm_movemask_pd(mask(op, x, y)) == 3;
    }
    static Vec compare(Comparison op, Vec x, Vec y) {
        return _mm_and_pd(mask(op, x, y), splat(1.0));
    }
    static Vec select(Vec condition, Vec yes, Vec no) {
        const Vec take = _mm_cmpneq_pd(condition, _mm_setzero_pd());
        return _mm_or_pd(_mm_and_pd(take, yes), _mm_andnot_pd(take, no));
    }
    static bool finite(Vec x) {
        // Both infinity and NaN have an all-ones exponent.
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const Vec exponent = splat(infinity);
        return _mm_movemask_pd(_mm_cmpeq_pd(_mm_and_pd(x, exponent), exponent)) == 0;
    }
    static Vec magnitude(Vec x) { return _mm_andnot_pd(splat(-0.0), x); }
    static bool allZero(Vec x) {
        return _mm_movemask_pd(_mm_cmpeq_pd(x, _mm_setzero_pd())) == 3;
    }
    static bool normal(Vec x) {
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const Vec exponent = splat(infinity);
        const Vec bits = _mm_and_pd(x, exponent);
        return _mm_movemask_pd(_mm_or_pd(_mm_cmpeq_pd(bits, _mm_setzero_pd()),
                                         _mm_cmpeq_pd(bits, exponent))) == 0;
    }
    static bool anyZero(Vec x) {
        return _mm_movemask_pd(_mm_cmpeq_pd(x, _mm_setzero_pd())) != 0;
    }
};
} // namespace

void runSse2(const Block& block) { runBlock<Sse2Ops>(block); }
} // namespace adjointforge::detail
