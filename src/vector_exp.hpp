#pragma once

namespace adjointforge::detail {

// Requires finite |x| <= 700, IEEE binary64 and round-to-nearest. Split
// ln(2) so k * hi is exact for every integer k in the reduced range.
template<class Ops>
inline typename Ops::Vec vectorExp(typename Ops::Vec x) {
    using Vec = typename Ops::Vec;
    const Vec bias = Ops::splat(0x1.8p52);
    const Vec rounded = Ops::add(Ops::mul(x, Ops::splat(1.4426950408889634)), bias);
    const Vec k = Ops::sub(rounded, bias);
    const Vec hi = Ops::mul(k, Ops::splat(0.6931471803691238));
    const Vec lo = Ops::mul(k, Ops::splat(1.9082149292705877e-10));
    const Vec r = Ops::sub(Ops::sub(x, hi), lo);
    const Vec t = Ops::mul(r, r);

    // Evaluate the degree-13 Taylor polynomial on |r| <= ln(2)/2
    // (up to reduction rounding). Keep the even and odd chains independent.
    const auto term = [&](double coefficient, Vec tail) {
        return Ops::add(Ops::splat(coefficient), Ops::mul(t, tail));
    };
    Vec even = Ops::splat(1.0 / 479001600.0);
    Vec odd = Ops::splat(1.0 / 6227020800.0);
    even = term(1.0 / 3628800.0, even);
    odd = term(1.0 / 39916800.0, odd);
    even = term(1.0 / 40320.0, even);
    odd = term(1.0 / 362880.0, odd);
    even = term(1.0 / 720.0, even);
    odd = term(1.0 / 5040.0, odd);
    even = term(1.0 / 24.0, even);
    odd = term(1.0 / 120.0, odd);
    even = term(0.5, even);
    odd = term(1.0 / 6.0, odd);
    const Vec tail = Ops::add(even, Ops::mul(r, odd));
    const Vec value = Ops::add(Ops::splat(1.0), Ops::add(r, Ops::mul(t, tail)));
    // The low 11 bits of rounded contain k modulo 2048. Adding the
    // exponent bias and shifting them into place constructs exactly 2^k.
    return Ops::mul(Ops::expScale(rounded), value);
}

} // namespace adjointforge::detail
