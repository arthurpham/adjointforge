#pragma once

#include "dispatch.hpp"
#include "vector_exp.hpp"

namespace adjointforge::detail {

// Given u = m * 2^k, m stays close to one. The odd series for
// log(m) = 2 atanh((m-1)/(m+1)) then has |s| <= 0.172.
template<class Ops>
inline typename Ops::Vec vectorLog(typename Ops::Vec x, typename Ops::Vec u, bool plusOne) {
    using Vec = typename Ops::Vec;
    const Vec one = Ops::splat(1.0), zero = Ops::splat(0.0);
    Vec k;
    const Vec m = Ops::logParts(u, k);
    Vec f = Ops::sub(m, one);
    Vec correction = zero;
    if (plusOne) {
        // Keep x directly on the central interval. Else recover the part
        // lost by rounding 1+x, subtracting the larger operand first.
        const Vec central = Ops::compare(Comparison::eq, k, zero);
        f = Ops::select(central, x, f);
        const Vec residual = Ops::select(Ops::compare(Comparison::gt, x, one),
            Ops::add(Ops::sub(x, u), one), Ops::sub(x, Ops::sub(u, one)));
        correction = Ops::select(central, zero, Ops::div(residual, u));
    }
    const Vec s = Ops::div(f, Ops::add(Ops::splat(2.0), f));
    const Vec t = Ops::mul(s, s), w = Ops::mul(t, t);
    const auto term = [&](double c, Vec y) { return Ops::add(Ops::splat(c), Ops::mul(w, y)); };
    Vec odd = Ops::splat(2.0/19.0), even = Ops::splat(2.0/21.0);
    odd = term(2.0/15.0, odd);
    even = term(2.0/17.0, even);
    odd = term(2.0/11.0, odd);
    even = term(2.0/13.0, even);
    odd = term(2.0/7.0, odd);
    even = term(2.0/9.0, even);
    odd = term(2.0/3.0, odd);
    even = term(2.0/5.0, even);
    const Vec tail = Ops::mul(t, Ops::add(odd, Ops::mul(t, even)));
    // 2*s = f - s*f. Apply the small corrections before adding k*ln(2).
    const Vec low = Ops::add(correction, Ops::mul(k, Ops::splat(1.9082149292705877e-10)));
    const Vec local = Ops::add(f, Ops::add(low, Ops::mul(s, Ops::sub(tail, f))));
    const Vec result = Ops::add(Ops::mul(k, Ops::splat(0.6931471803691238)), local);
    if (!plusOne) return result;
    return Ops::select(Ops::compare(Comparison::le, Ops::magnitude(x), Ops::splat(0x1p-54)),
                       x, result);
}

inline bool isNormalDistribution(Unary op) {
    return op == Unary::normal_pdf || op == Unary::normal_cdf;
}

template<class Ops>
inline bool normalRange(Unary op, typename Ops::Vec x) {
    const auto limit = Ops::splat(op == Unary::normal_cdf ? 8.0 : 36.0);
    return Ops::allZero(Ops::compare(Comparison::gt, Ops::magnitude(x), limit));
}

template<class Ops>
inline typename Ops::Vec gaussian(typename Ops::Vec x) {
    return vectorExp<Ops>(Ops::mul(Ops::mul(Ops::splat(-0.5), x), x));
}

// Interpolate exp(z*z/2) * Phi(-z) with a degree 10/11 rational
// function on [0,8]. Its positive coefficients avoid cancellation.
// See docs/vector-math.md for the interpolation equations and nodes.
template<class Ops>
inline typename Ops::Vec vectorCdf(typename Ops::Vec x, typename Ops::Vec weight) {
    using Vec = typename Ops::Vec;
    constexpr double numerator[] = {
        0.5, 0.7910988099344588, 0.6237729163967033,
        0.3153399952369468, 0.1119592051166099, 0.029009699673824194,
        0.005543741480243293, 0.0007718562949826455, 0.00007514407045375547,
        0.000004645047618728927, 1.3979970277206532e-7
    };
    constexpr double denominator[] = {
        1, 2.380082180671783, 2.6465766581934322,
        1.8182630749594808, 0.8594043912574748, 0.2941629401278538,
        0.07462800669662295, 0.014083756389399125, 0.001946400226126047,
        0.00018870867741563313, 0.00001164340770049563, 3.5042588773422966e-7
    };
    const Vec z = Ops::magnitude(x);
    Vec p = Ops::splat(numerator[10]), q = Ops::splat(denominator[11]);
    for (int i = 9; i >= 0; --i) {
        p = Ops::add(Ops::mul(p, z), Ops::splat(numerator[i]));
        q = Ops::add(Ops::mul(q, z), Ops::splat(denominator[i+1]));
    }
    q = Ops::add(Ops::mul(q, z), Ops::splat(denominator[0]));
    // Compute the small tail directly, even when the other tail rounds to one.
    const Vec tail = Ops::mul(weight, Ops::div(p, q));
    const Vec result = Ops::select(Ops::compare(Comparison::lt, x, Ops::splat(0.0)),
                                   tail, Ops::sub(Ops::splat(1.0), tail));
    // Avoid losing the sign of a very small shift around the median.
    const Vec center = Ops::add(Ops::splat(0.5), Ops::mul(x, Ops::splat(invSqrtTwoPi)));
    return Ops::select(Ops::compare(Comparison::lt, z, Ops::splat(0x1p-18)), center, result);
}

template<class Ops>
inline bool packedUnary(Unary op, typename Ops::Vec x, typename Ops::Vec& result) {
    if (op == Unary::log || op == Unary::log1p) {
        const auto u = op == Unary::log ? x : Ops::add(Ops::splat(1.0), x);
        if (!Ops::normal(u) || Ops::anyZero(Ops::compare(Comparison::gt, u, Ops::splat(0.0))))
            return false;
        result = vectorLog<Ops>(x, u, op == Unary::log1p);
        return true;
    }
    if (!isNormalDistribution(op) || !normalRange<Ops>(op, x)) return false;
    const auto weight = gaussian<Ops>(x);
    result = op == Unary::normal_pdf ? Ops::mul(Ops::splat(invSqrtTwoPi), weight)
                                     : vectorCdf<Ops>(x, weight);
    return true;
}

template<class Ops>
inline bool normalDerivative(Unary op, typename Ops::Vec x, typename Ops::Vec value,
                             typename Ops::Vec seed, typename Ops::Vec& result) {
    if (!normalRange<Ops>(op, x)) return false;
    if (op == Unary::normal_cdf) {
        result = Ops::mul(Ops::splat(invSqrtTwoPi), Ops::mul(seed, gaussian<Ops>(x)));
    } else {
        // Near zero apply the seed before the PDF to retain small derivatives.
        // For |x| >= 1 multiply x into the density first to avoid overflow.
        const auto small = Ops::compare(Comparison::lt, Ops::magnitude(x), Ops::splat(1.0));
        const auto left = Ops::select(small, seed, value);
        const auto right = Ops::select(small, value, seed);
        result = Ops::mul(Ops::mul(Ops::neg(x), left), right);
    }
    return true;
}

template<class Ops>
inline bool normalCurvature(Unary op, typename Ops::Vec x, typename Ops::Vec seed,
                            typename Ops::Vec dx, typename Ops::Vec& result) {
    if (!normalRange<Ops>(op, x)) return false;
    const auto one = Ops::splat(1.0);
    const auto factor = op == Unary::normal_cdf ? Ops::neg(x)
        : Ops::mul(Ops::sub(x, one), Ops::add(x, one));
    // Preserve the scalar multiplication order. If an intermediate loses
    // range, retry with exponent-scaled arithmetic before touching adjoints.
    auto term = Ops::mul(gaussian<Ops>(x), factor);
    if (!Ops::normal(term)) return false;
    term = Ops::mul(term, Ops::splat(invSqrtTwoPi));
    if (!Ops::normal(term)) return false;
    term = Ops::mul(term, seed);
    if (!Ops::normal(term)) return false;
    result = Ops::mul(term, dx);
    return Ops::normal(result);
}

} // namespace adjointforge::detail
