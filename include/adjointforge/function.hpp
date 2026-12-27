#pragma once

#include "detail/tangent.hpp"
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <memory>
#include <type_traits>

namespace adjointforge {

// Scratch memory for one evaluation stream. The workspace holds its program
// alive and can be reused after a failed forward or reverse pass.
class Workspace {
    friend class Function;
    using Index = detail::Index;
    enum class State { empty, inputs, values, gradients };
    State state_ = State::empty;
    std::shared_ptr<const detail::Program> program_;
    std::vector<double> values_;
    std::vector<double> adjoints_;

    explicit Workspace(std::shared_ptr<const detail::Program> program)
        : program_(std::move(program)), values_(program_->nodes.size()),
          adjoints_(values_.size()) {}

public:
    Workspace(const Workspace&) = default;
    Workspace(Workspace&&) noexcept = default;

    // Keep the program and both buffers together if copying runs out of memory.
    Workspace& operator=(Workspace other) noexcept {
        std::swap(state_, other.state_);
        program_.swap(other.program_);
        values_.swap(other.values_);
        adjoints_.swap(other.adjoints_);
        return *this;
    }

    void setInputs(const double* data, Index count) {
        state_ = State::empty;
        if (!program_) throw std::logic_error("Moved workspace");
        if (count != program_->inputs || (!data && count))
            throw std::invalid_argument("Wrong input buffer or count");
        for (Index i = 0; i < count; ++i)
            values_[i] = detail::inputValue(data[i]);
        state_ = State::inputs;
    }
    void setInputs(std::initializer_list<double> inputs) {
        setInputs(inputs.begin(), inputs.size());
    }
    void setInputs(const std::vector<double>& inputs) {
        setInputs(inputs.data(), inputs.size());
    }

    double value(Index output = 0) const {
        if (!program_ || state_ < State::values)
            throw std::logic_error("Run forward before reading values");
        return values_[program_->outputs.at(output)];
    }
    double gradient(Index input) const {
        if (!program_ || state_ != State::gradients)
            throw std::logic_error("Run reverse before reading gradients");
        if (input >= program_->inputs) throw std::out_of_range("Input index");
        return adjoints_[input];
    }
};

class Function {
    friend class Tape;
    friend Function optimize(const Function&);
    using Index = detail::Index;
    using State = Workspace::State;
    std::shared_ptr<const detail::Program> program_;

    explicit Function(std::shared_ptr<const detail::Program> program)
        : program_(std::move(program)) {}

    void require(const Workspace& w, State minimum) const {
        if (program_ != w.program_) throw std::invalid_argument("Incompatible workspace");
        if (w.state_ < minimum) throw std::logic_error("Missing inputs or forward values");
    }

    void resetAdjoints(Workspace& w) const {
        require(w, State::values);
        w.state_ = State::values;
        std::fill(w.adjoints_.begin(), w.adjoints_.end(), 0.0);
    }

    void propagate(Workspace& w) const {
        using detail::Op;
        const auto& nodes = program_->nodes;
        const auto& v = w.values_;
        auto& adj = w.adjoints_;
        auto add = [&](Index slot, double delta) {
            if (nodes[slot].active) adj[slot] = detail::checked(adj[slot] + delta);
        };
        for (Index i = nodes.size(); i-- > inputCount();) {
            const auto& n = nodes[i];
            const double d = adj[i];
            if (d == 0.0 || !n.active) continue;
            const auto a = n.a, b = n.b;
            // Identical operands cancel exactly. Accumulating each term can
            // erase an existing gradient or overflow before cancellation.
            if (a == b && (n.op == Op::sub || n.op == Op::div)) continue;
            switch (n.op) {
            case Op::input:
            case Op::constant: break;
            case Op::unary:
                add(a, detail::unaryPullback(n.unary, v[a], v[i], d));
                break;
            case Op::compare: break;
            case Op::choose: add(v[a] != 0.0 ? b : n.c, d); break;
            case Op::fused:
                // Combine repeated operands before touching accumulated
                // adjoints. Large opposite terms can erase a small gradient.
                if (a == n.c && b == n.c) {
                    add(a, d * (2.0 * v[a] + 1.0));
                } else if (a == n.c) {
                    add(a, std::fma(d, v[b], d));
                    add(b, d * v[a]);
                } else if (b == n.c) {
                    add(a, d * v[b]);
                    add(b, std::fma(d, v[a], d));
                } else {
                    add(a, d * v[b]);
                    add(b, d * v[a]);
                    add(n.c, d);
                }
                break;
            case Op::binary: {
                if (a == b && n.binary == detail::Binary::angle) break;
                const auto partials = detail::binaryPullback(n.binary, v[a], v[b], v[i], d,
                                                             nodes[b].active);
                add(a, partials.first);
                add(b, partials.second);
                break;
            }
            case Op::add: add(a, d); add(b, d); break;
            case Op::sub: add(a, d); add(b, -d); break;
            case Op::mul: add(a, d * v[b]); add(b, d * v[a]); break;
            case Op::div:
                add(a, d / v[b]);
                add(b, -detail::denominatorContribution(d, v[a], v[b], v[i]));
                break;
            }
        }
        w.state_ = State::gradients;
    }

public:
    Function(const Function&) = default;
    Function& operator=(const Function&) = default;

    Index inputCount() const noexcept { return program_->inputs; }
    Index outputCount() const noexcept { return program_->outputs.size(); }
    Index nodeCount() const noexcept { return program_->nodes.size(); }
    bool accepts(const Workspace& w) const noexcept { return program_ == w.program_; }

    Workspace createWorkspace() const { return Workspace(program_); }

    void forward(Workspace& w) const {
        require(w, State::inputs);
        w.state_ = State::inputs;
        for (Index i = inputCount(); i < nodeCount(); ++i)
            w.values_[i] = detail::checked(detail::evaluateNode(program_->nodes, i, w.values_));
        w.state_ = State::values;
    }

    // Directional derivative for every output in one tangent sweep. Share
    // reverse scratch storage and keep the original forward values intact.
    void jvp(Workspace& w, const std::vector<double>& direction,
             std::vector<double>& result) const {
        require(w, State::values);
        if (&direction == &result || direction.size() != inputCount() ||
            result.size() != outputCount())
            throw std::invalid_argument("Invalid directional derivative buffers");
        for (double x : direction) detail::inputValue(x);
        w.state_ = State::values;
        auto& d = w.adjoints_;
        detail::markPaths(*program_, w.values_, d);
        std::copy(direction.begin(), direction.end(), d.begin());
        for (Index i = inputCount(); i < nodeCount(); ++i)
            d[i] = detail::checked(detail::tangent(*program_, i, w.values_, d));
        for (Index i = 0; i < outputCount(); ++i) result[i] = d[program_->outputs[i]];
    }

    // Full Jacobian in output-major order. Do not leave a partially
    // computed matrix looking valid if any reverse sweep fails.
    void jacobian(Workspace& w, std::vector<double>& destination) const {
        require(w, State::values);
        if (inputCount() > destination.max_size() / outputCount())
            throw std::length_error("Jacobian exceeds vector capacity");
        if (destination.size() != outputCount() * inputCount())
            throw std::invalid_argument("Wrong Jacobian size");
        try {
            for (Index row = 0; row < outputCount(); ++row) {
                reverse(w, row);
                for (Index col = 0; col < inputCount(); ++col)
                    destination[row * inputCount() + col] = w.adjoints_[col];
            }
        } catch (...) {
            std::fill(destination.begin(), destination.end(), std::numeric_limits<double>::quiet_NaN());
            throw;
        }
    }

    // One row of the Jacobian.
    void reverse(Workspace& w, Index output = 0) const {
        resetAdjoints(w);
        w.adjoints_[program_->outputs.at(output)] = 1.0;
        propagate(w);
    }

    // Floating point arguments are seeds, never implicit output indices.
    template<class T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
    void reverse(Workspace&, T) const = delete;

    // Vector-Jacobian product. Multiple outputs can refer to the same node.
    void reverse(Workspace& w, const double* seeds, Index count) const {
        resetAdjoints(w);
        if (!seeds || count != outputCount()) throw std::invalid_argument("Wrong seed buffer or count");
        for (Index i = 0; i < count; ++i) {
            auto& d = w.adjoints_[program_->outputs[i]];
            d = detail::checked(d + detail::inputValue(seeds[i]));
        }
        propagate(w);
    }
    void reverse(Workspace& w, std::initializer_list<double> seeds) const {
        reverse(w, seeds.begin(), seeds.size());
    }
    void reverse(Workspace& w, const std::vector<double>& seeds) const {
        reverse(w, seeds.data(), seeds.size());
    }
};

} // namespace adjointforge
