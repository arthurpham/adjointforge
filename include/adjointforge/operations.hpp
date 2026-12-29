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
    static Scalar custom(const std::shared_ptr<const CustomRule>& rule,
                         const Scalar& x, const Scalar& y) {
        if (x.graph_ && y.graph_ && x.graph_ != y.graph_)
            throw std::invalid_argument("Different recordings");
        const auto& owner = x.graph_ ? x.graph_ : y.graph_;
        if (owner) {
            if (owner->nodes.empty()) throw std::logic_error("Recording is closed");
            owner->rules.try_emplace(rule.get(), rule);
        }
        Node n{Op::custom};
        n.rule = rule.get();
        return Scalar::apply(n, x, y);
    }

    static Scalar binary(Binary op, const Scalar& x, const Scalar& y) {
        Node n{Op::binary};
        n.binary = op;
        return Scalar::apply(n, x, y);
    }

    static Predicate predicate(Comparison cmp, const Scalar& x, const Scalar& y) {
        Node n{Op::compare};
        n.comparison = cmp;
        return Predicate(Scalar::apply(n, x, y));
    }

    static Scalar ternary(Op op, const Scalar& x, const Scalar& y, const Scalar& z) {
        return Scalar::apply(op, x, y, z);
    }

    static Scalar choose(bool condition, const Scalar& yes, const Scalar& no) {
        if (yes.graph_ && no.graph_ && yes.graph_ != no.graph_)
            throw std::invalid_argument("Different recordings");
        return condition ? yes : no;
    }

    static const Scalar& test(const Predicate& p) { return p.test_; }
};
} // namespace detail

inline Scalar pow(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::power, a, b);
}

inline Scalar atan2(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::angle, a, b);
}

inline Scalar hypot(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::hypotenuse, a, b);
}

inline Scalar (min)(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::minimum, a, b);
}

inline Scalar (max)(const Scalar& a, const Scalar& b) {
    return detail::Record::binary(detail::Binary::maximum, a, b);
}

inline Predicate operator<(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::lt, a, b);
}

inline Predicate operator<=(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::le, a, b);
}

inline Predicate operator==(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::eq, a, b);
}

inline Predicate operator!=(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::ne, a, b);
}

inline Predicate operator>(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::gt, a, b);
}

inline Predicate operator>=(const Scalar& a, const Scalar& b) {
    return detail::Record::predicate(detail::Comparison::ge, a, b);
}

inline double select(bool condition, double yes, double no) { return condition ? yes : no; }

inline Scalar select(bool condition, const Scalar& yes, const Scalar& no) {
    return detail::Record::choose(condition, yes, no);
}

inline Scalar select(const Predicate& p, const Scalar& yes, const Scalar& no) {
    return detail::Record::ternary(detail::Op::choose, detail::Record::test(p), yes, no);
}

inline Scalar fma(const Scalar& a, const Scalar& b, const Scalar& c) {
    return detail::Record::ternary(detail::Op::fused, a, b, c);
}

} // namespace adjointforge
