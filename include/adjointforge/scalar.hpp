#pragma once

#include "detail/graph.hpp"
#include <memory>

namespace adjointforge {

class Tape;
namespace detail { struct Record; }

// A handle owns its recording, so neither the recorder's address nor the
// vector's storage is part of the lifetime contract.
class Scalar {
    friend class Tape;
    friend struct detail::Record;
    std::shared_ptr<detail::Graph> graph_;
    detail::Index id_ = 0;
    double literal_ = 0.0;

    Scalar(std::shared_ptr<detail::Graph> graph, detail::Index id)
        : graph_(std::move(graph)), id_(id) {}

    detail::Index slot(detail::Graph& graph) const {
        if (graph_) return id_;
        return graph.append({detail::Op::constant, 0, 0, literal_});
    }

    static Scalar apply(detail::Node n, const Scalar& x, const Scalar& y = 0.0,
                        const Scalar& z = 0.0) {
        const auto& owner = x.graph_ ? x.graph_ : (y.graph_ ? y.graph_ : z.graph_);
        if (!owner) {
            return detail::checked(detail::compute(n, x.literal_, y.literal_, z.literal_, false));
        }
        if ((y.graph_ && owner != y.graph_) || (z.graph_ && owner != z.graph_))
            throw std::invalid_argument("Different recordings");
        // Every live recorded handle has at least one node. An explicit
        // finalizeAndReset detaches that buffer from all existing handles.
        if (owner->nodes.empty()) throw std::logic_error("Recording is closed");
        n.a = x.slot(*owner);
        if (n.op != detail::Op::unary) n.b = y.slot(*owner);
        if (n.ternary()) n.c = z.slot(*owner);
        return {owner, owner->append(n)};
    }

    Scalar unary(detail::Unary op) const {
        return apply({detail::Op::unary, 0, 0, 0.0, op}, *this);
    }

public:
    // Passive constants have no recording and can be reused with any model.
    Scalar() = default;
    Scalar(double value) : literal_(detail::inputValue(value)) {}
    Scalar(const Scalar&) = default;
    Scalar& operator=(const Scalar&) = default;

    Scalar operator+() const { return *this; }
    Scalar operator-() const { return unary(detail::Unary::neg); }

    friend Scalar operator+(const Scalar& a, const Scalar& b) {
        return apply(detail::Op::add, a, b);
    }
    Scalar& operator+=(const Scalar& rhs) { return *this = *this + rhs; }

    friend Scalar operator-(const Scalar& a, const Scalar& b) {
        return apply(detail::Op::sub, a, b);
    }
    Scalar& operator-=(const Scalar& rhs) { return *this = *this - rhs; }

    friend Scalar operator*(const Scalar& a, const Scalar& b) {
        return apply(detail::Op::mul, a, b);
    }
    Scalar& operator*=(const Scalar& rhs) { return *this = *this * rhs; }

    friend Scalar operator/(const Scalar& a, const Scalar& b) {
        return apply(detail::Op::div, a, b);
    }
    Scalar& operator/=(const Scalar& rhs) { return *this = *this / rhs; }

    Scalar exp() const { return unary(detail::Unary::exp); }
    Scalar log() const { return unary(detail::Unary::log); }
    Scalar sqrt() const { return unary(detail::Unary::sqrt); }
    Scalar expm1() const { return unary(detail::Unary::expm1); }
    Scalar log1p() const { return unary(detail::Unary::log1p); }
    Scalar sin() const { return unary(detail::Unary::sin); }
    Scalar cos() const { return unary(detail::Unary::cos); }
    Scalar tan() const { return unary(detail::Unary::tan); }
    Scalar atan() const { return unary(detail::Unary::atan); }
    Scalar sinh() const { return unary(detail::Unary::sinh); }
    Scalar cosh() const { return unary(detail::Unary::cosh); }
    Scalar tanh() const { return unary(detail::Unary::tanh); }
    Scalar abs() const { return unary(detail::Unary::abs); }
    Scalar erf() const { return unary(detail::Unary::erf); }
    Scalar erfc() const { return unary(detail::Unary::erfc); }
    Scalar normal_pdf() const { return unary(detail::Unary::normal_pdf); }
    Scalar normal_cdf() const { return unary(detail::Unary::normal_cdf); }
};

// Unqualified calls such as using std::exp; exp(x) work for both scalar types.
inline Scalar exp(const Scalar& x) { return x.exp(); }
inline Scalar log(const Scalar& x) { return x.log(); }
inline Scalar sqrt(const Scalar& x) { return x.sqrt(); }
inline Scalar expm1(const Scalar& x) { return x.expm1(); }
inline Scalar log1p(const Scalar& x) { return x.log1p(); }
inline Scalar sin(const Scalar& x) { return x.sin(); }
inline Scalar cos(const Scalar& x) { return x.cos(); }
inline Scalar tan(const Scalar& x) { return x.tan(); }
inline Scalar atan(const Scalar& x) { return x.atan(); }
inline Scalar sinh(const Scalar& x) { return x.sinh(); }
inline Scalar cosh(const Scalar& x) { return x.cosh(); }
inline Scalar tanh(const Scalar& x) { return x.tanh(); }
inline Scalar abs(const Scalar& x) { return x.abs(); }
inline Scalar erf(const Scalar& x) { return x.erf(); }
inline Scalar erfc(const Scalar& x) { return x.erfc(); }
inline Scalar normal_pdf(const Scalar& x) { return x.normal_pdf(); }
inline Scalar normal_cdf(const Scalar& x) { return x.normal_cdf(); }

inline double normal_pdf(double x) {
    return detail::unaryValue(detail::Unary::normal_pdf, x);
}

inline double normal_cdf(double x) {
    return detail::unaryValue(detail::Unary::normal_cdf, x);
}

} // namespace adjointforge
