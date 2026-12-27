#pragma once

#include "detail/division.hpp"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace adjointforge {

class Tape {
    using Index = std::size_t;
    enum class Op { input, constant, add, sub, mul, div, exponential, logarithm };
    struct Node {
        Op op;
        Index a, b;
        double literal;
    };
    std::vector<Node> nodes_;
    Index inputs_ = 0;

public:
    // Handles borrow their tape. Its address must remain stable.
    Tape() = default;
    Tape(const Tape&) = delete;
    Tape& operator=(const Tape&) = delete;

    class Var {
        friend class Tape;
        Tape* tape_;
        Index id_;
        Var(Tape* tape, Index id) : tape_(tape), id_(id) {}

    public:
        Var operator+(Var rhs) const { return tape_->record(Op::add, *this, rhs); }
        Var operator-(Var rhs) const { return tape_->record(Op::sub, *this, rhs); }
        Var operator*(Var rhs) const { return tape_->record(Op::mul, *this, rhs); }
        Var operator/(Var rhs) const { return tape_->record(Op::div, *this, rhs); }
        Var exp() const { return tape_->record(Op::exponential, *this, *this); }
        Var log() const { return tape_->record(Op::logarithm, *this, *this); }
    };

    struct Result {
        double value;
        std::vector<double> gradient;
    };

    Var input() {
        nodes_.push_back({Op::input, inputs_, 0, 0.0});
        ++inputs_;
        return Var(this, nodes_.size() - 1);
    }

    Var constant(double value) {
        nodes_.push_back({Op::constant, 0, 0, value});
        return Var(this, nodes_.size() - 1);
    }

    Result evaluate(Var output, const std::vector<double>& inputs) const {
        check(output);
        if (inputs.size() != inputs_)
            throw std::invalid_argument("Wrong input count");

        const Index count = output.id_ + 1;
        std::vector<double> v(count), adj(count);
        for (Index i = 0; i < count; ++i) {
            const auto& n = nodes_[i];
            switch (n.op) {
            case Op::input:       v[i] = inputs[n.a]; break;
            case Op::constant:    v[i] = n.literal; break;
            case Op::add:         v[i] = v[n.a] + v[n.b]; break;
            case Op::sub:         v[i] = v[n.a] - v[n.b]; break;
            case Op::mul:         v[i] = v[n.a] * v[n.b]; break;
            case Op::div:         v[i] = v[n.a] / v[n.b]; break;
            case Op::exponential: v[i] = std::exp(v[n.a]); break;
            case Op::logarithm:   v[i] = std::log(v[n.a]); break;
            }
        }

        Result result{v.back(), std::vector<double>(inputs_)};
        adj.back() = 1.0;
        for (Index i = count; i-- > 0;) {
            const auto& n = nodes_[i];
            const double d = adj[i];
            if (d == 0.0) continue;
            switch (n.op) {
            case Op::input: result.gradient[n.a] = d; break;
            case Op::constant: break;
            case Op::add:
                adj[n.a] += d;
                adj[n.b] += d;
                break;
            case Op::sub:
                adj[n.a] += d;
                adj[n.b] -= d;
                break;
            case Op::mul:
                adj[n.a] += d * v[n.b];
                adj[n.b] += d * v[n.a];
                break;
            case Op::div:
                adj[n.a] += d / v[n.b];
                adj[n.b] -= detail::denominatorContribution(d, v[n.a], v[n.b], v[i]);
                break;
            case Op::exponential: adj[n.a] += d * v[i]; break;
            case Op::logarithm: adj[n.a] += d / v[n.a]; break;
            }
        }
        return result;
    }

private:
    void check(Var x) const {
        if (x.tape_ != this)
            throw std::invalid_argument("Variable belongs to another tape");
    }

    Var record(Op op, Var a, Var b) {
        check(a);
        check(b);
        nodes_.push_back({op, a.id_, b.id_, 0.0});
        return Var(this, nodes_.size() - 1);
    }
};

} // namespace adjointforge
