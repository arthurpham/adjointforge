#pragma once

#include "scalar.hpp"

namespace adjointforge {

// A comparison has no conversion to bool. Its value is known only at replay.
class Predicate {
    friend struct detail::Record;
    Scalar test_;
    explicit Predicate(const Scalar& test) : test_(test) {}
};

namespace detail {
struct Record {
    static Scalar literal(const Scalar& x, double value) { return x.constant(value); }

    static void same(const Scalar& x, const Scalar& y) {
        if (x.graph_ != y.graph_) throw std::invalid_argument("Different recordings");
    }

    static Scalar binary(Binary op, const Scalar& x, const Scalar& y) {
        same(x, y);
        Node n{Op::binary, x.id_, y.id_};
        n.binary = op;
        return {x.graph_, x.graph_->append(n)};
    }

    static Predicate predicate(Comparison cmp, const Scalar& x, const Scalar& y) {
        same(x, y);
        Node n{Op::compare, x.id_, y.id_};
        n.comparison = cmp;
        return Predicate(Scalar(x.graph_, x.graph_->append(n)));
    }

    static Scalar ternary(Op op, const Scalar& x, const Scalar& y, const Scalar& z) {
        same(x, y);
        same(x, z);
        Node n{op, x.id_, y.id_};
        n.c = z.id_;
        return {x.graph_, x.graph_->append(n)};
    }

    static const Scalar& test(const Predicate& p) { return p.test_; }
};
} // namespace detail

inline Scalar pow(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::power, a, b);
}
inline Scalar pow(const Scalar& a, double b) {
    return pow(a, detail::Record::literal(a, b));
}
inline Scalar pow(double a, const Scalar& b) {
    return pow(detail::Record::literal(b, a), b);
}

inline Scalar atan2(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::angle, a, b);
}
inline Scalar atan2(const Scalar& a, double b) {
    return atan2(a, detail::Record::literal(a, b));
}
inline Scalar atan2(double a, const Scalar& b) {
    return atan2(detail::Record::literal(b, a), b);
}

inline Scalar hypot(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::hypotenuse, a, b);
}
inline Scalar hypot(const Scalar& a, double b) {
    return hypot(a, detail::Record::literal(a, b));
}
inline Scalar hypot(double a, const Scalar& b) {
    return hypot(detail::Record::literal(b, a), b);
}

inline Scalar (min)(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::minimum, a, b);
}
inline Scalar (min)(const Scalar& a, double b) {
    return (min)(a, detail::Record::literal(a, b));
}
inline Scalar (min)(double a, const Scalar& b) {
    return (min)(detail::Record::literal(b, a), b);
}

inline Scalar (max)(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::maximum, a, b);
}
inline Scalar (max)(const Scalar& a, double b) {
    return (max)(a, detail::Record::literal(a, b));
}
inline Scalar (max)(double a, const Scalar& b) {
    return (max)(detail::Record::literal(b, a), b);
}

inline Predicate operator<(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::lt, a, b);
}
inline Predicate operator<(const Scalar& a, double b) {
    return operator<(a, detail::Record::literal(a, b));
}
inline Predicate operator<(double a, const Scalar& b) {
    return operator<(detail::Record::literal(b, a), b);
}

inline Predicate operator<=(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::le, a, b);
}
inline Predicate operator<=(const Scalar& a, double b) {
    return operator<=(a, detail::Record::literal(a, b));
}
inline Predicate operator<=(double a, const Scalar& b) {
    return operator<=(detail::Record::literal(b, a), b);
}

inline Predicate operator==(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::eq, a, b);
}
inline Predicate operator==(const Scalar& a, double b) {
    return operator==(a, detail::Record::literal(a, b));
}
inline Predicate operator==(double a, const Scalar& b) {
    return operator==(detail::Record::literal(b, a), b);
}

inline Predicate operator!=(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::ne, a, b);
}
inline Predicate operator!=(const Scalar& a, double b) {
    return operator!=(a, detail::Record::literal(a, b));
}
inline Predicate operator!=(double a, const Scalar& b) {
    return operator!=(detail::Record::literal(b, a), b);
}

inline Predicate operator>(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::gt, a, b);
}
inline Predicate operator>(const Scalar& a, double b) {
    return operator>(a, detail::Record::literal(a, b));
}
inline Predicate operator>(double a, const Scalar& b) {
    return operator>(detail::Record::literal(b, a), b);
}

inline Predicate operator>=(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::ge, a, b);
}
inline Predicate operator>=(const Scalar& a, double b) {
    return operator>=(a, detail::Record::literal(a, b));
}
inline Predicate operator>=(double a, const Scalar& b) {
    return operator>=(detail::Record::literal(b, a), b);
}

inline double select(bool condition, double yes, double no) { return condition ? yes : no; }

inline Scalar select(const Predicate& p, const Scalar& yes, const Scalar& no) {
    return detail::Record::ternary(detail::Op::choose, detail::Record::test(p), yes, no);
}
inline Scalar select(const Predicate& p, const Scalar& yes, double no) {
    return select(p, yes, detail::Record::literal(yes, no));
}
inline Scalar select(const Predicate& p, double yes, const Scalar& no) {
    return select(p, detail::Record::literal(no, yes), no);
}
inline Scalar select(const Predicate& p, double yes, double no) {
    return select(p, detail::Record::literal(detail::Record::test(p), yes), no);
}

inline Scalar fma(const Scalar& a, const Scalar& b, const Scalar& c) {
    return detail::Record::ternary(detail::Op::fused, a, b, c);
}
inline Scalar fma(const Scalar& a, const Scalar& b, double c) {
    return fma(a, b, detail::Record::literal(a, c));
}
inline Scalar fma(const Scalar& a, double b, const Scalar& c) {
    return fma(a, detail::Record::literal(a, b), c);
}
inline Scalar fma(double a, const Scalar& b, const Scalar& c) {
    return fma(detail::Record::literal(b, a), b, c);
}
inline Scalar fma(const Scalar& a, double b, double c) {
    return fma(a, detail::Record::literal(a, b), c);
}
inline Scalar fma(double a, const Scalar& b, double c) {
    return fma(detail::Record::literal(b, a), b, c);
}
inline Scalar fma(double a, double b, const Scalar& c) {
    return fma(detail::Record::literal(c, a), b, c);
}

} // namespace adjointforge
