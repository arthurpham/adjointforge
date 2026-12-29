#pragma once

#include "detail/tangent.hpp"
#include "detail/pullback.hpp"
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <memory>
#include <type_traits>

namespace adjointforge {

// Prepared storage never grows during evaluation.
enum class WorkspaceMode { valuesAndGradients, valuesOnly };

// Scratch memory for one evaluation stream. The workspace holds its program
// alive and can be reused after a failed forward or reverse pass.
class Workspace {
    friend class Function;
    friend class SparseJacobian;
    friend class SecondOrder;
    using Index = detail::Index;
    enum class State { empty, inputs, values, gradients };
    State state_ = State::empty;
    std::shared_ptr<const detail::Program> program_;
    std::vector<double> values_;
    std::vector<double> adjoints_;

    Workspace(std::shared_ptr<const detail::Program> program, WorkspaceMode mode)
        : program_(std::move(program)), values_(program_->nodes.size()),
          adjoints_(mode == WorkspaceMode::valuesOnly ? 0 : values_.size()) {}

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

    bool supportsDerivatives() const noexcept { return !adjoints_.empty(); }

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

struct DeserializeLimits;

class Function {
    friend class Tape;
    friend class Accelerator;
    friend class HvpAccelerator;
    friend class JvpAccelerator;
    friend class ValuePlan;
    friend class CheckpointPlan;
    friend class SparseJacobian;
    friend class AcceleratorCache;
    friend class CustomRegistry;
    friend class SecondOrder;
    friend Function optimize(const Function&);
    friend std::vector<std::uint8_t> serialize(const Function&);
    friend std::size_t serializeInto(const Function&, std::uint8_t*, std::uint64_t);
    friend Function deserializeFrom(const std::uint8_t*, std::uint64_t, DeserializeLimits);
    using Index = detail::Index;
    using State = Workspace::State;
    std::shared_ptr<const detail::Program> program_;

    explicit Function(std::shared_ptr<const detail::Program> program)
        : program_(std::move(program)) {}

    void require(const Workspace& w, State minimum) const {
        if (program_ != w.program_) throw std::invalid_argument("Incompatible workspace");
        if (w.state_ < minimum) throw std::logic_error("Missing inputs or forward values");
    }

    void requireDerivatives(const Workspace& w) const {
        require(w, State::values);
        if (!w.supportsDerivatives()) throw std::invalid_argument("Value-only workspace");
    }

    void beginReverse(Workspace& w) const {
        requireDerivatives(w);
        w.state_ = State::values;
    }

    // Concurrent reverse sweeps can share the same read-only primal values.
    // Every operand precedes its user. Nodes after the last seed cannot
    // contribute to this sweep, even when they retain old scratch values.
    void propagate(const std::vector<double>& v, std::vector<double>& adj, Index stop) const {
        const auto& nodes = program_->nodes;
        auto add = [&](Index slot, double delta) {
            if (nodes[slot].active) adj[slot] = detail::checked(adj[slot] + delta);
        };
        for (Index i = stop; i-- > inputCount();) {
            const auto& n = nodes[i];
            const double d = adj[i];
            if (d == 0.0 || !n.active) continue;
            detail::pullback(nodes, i, v, d, add);
        }
    }

    void propagate(Workspace& w, Index stop) const {
        propagate(w.values_, w.adjoints_, stop);
        w.state_ = State::gradients;
    }

public:
    Function(const Function&) = default;
    Function& operator=(const Function&) = default;

    Index inputCount() const noexcept { return program_->inputs; }
    Index outputCount() const noexcept { return program_->outputs.size(); }
    Index nodeCount() const noexcept { return program_->nodes.size(); }
    Index customFunctionCount() const noexcept { return program_->rules.size(); }
    bool accepts(const Workspace& w) const noexcept { return program_ == w.program_; }

    // Logical buffer bytes. Use wide arithmetic even on a 32-bit host.
    std::uint64_t workspaceBytes(WorkspaceMode mode = WorkspaceMode::valuesAndGradients) const noexcept {
        const auto bytes = static_cast<std::uint64_t>(nodeCount()) * sizeof(double);
        return mode == WorkspaceMode::valuesOnly ? bytes : bytes * 2;
    }

    Workspace createWorkspace(WorkspaceMode mode = WorkspaceMode::valuesAndGradients) const {
        return Workspace(program_, mode);
    }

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
        requireDerivatives(w);
        if (&direction == &result || direction.size() != inputCount() ||
            result.size() != outputCount())
            throw std::invalid_argument("Invalid directional derivative buffers");
        directional(w, direction.data(), result.data());
    }

private:
    // The vector API and packed fallback both validate buffer shapes first.
    void directional(Workspace& w, const double* direction, double* result) const {
        for (Index i = 0; i < inputCount(); ++i) detail::inputValue(direction[i]);
        w.state_ = State::values;
        auto& d = w.adjoints_;
        detail::markPaths(*program_, w.values_, d);
        if (inputCount()) std::copy_n(direction, inputCount(), d.data());
        for (Index i = inputCount(); i < nodeCount(); ++i)
            d[i] = detail::checked(detail::tangent(*program_, i, w.values_, d));
        for (Index i = 0; i < outputCount(); ++i) result[i] = d[program_->outputs[i]];
    }

public:
    // Full Jacobian in output-major order. Do not leave a partially
    // computed matrix looking valid if any reverse sweep fails.
    void jacobian(Workspace& w, std::vector<double>& destination) const {
        requireDerivatives(w);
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
        beginReverse(w);
        const auto root = program_->outputs.at(output);
        const auto stop = (std::max)(inputCount(), root + 1);
        std::fill_n(w.adjoints_.begin(), stop, 0.0);
        w.adjoints_[root] = 1.0;
        propagate(w, stop);
    }

    // Floating point arguments are seeds, never implicit output indices.
    template<class T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
    void reverse(Workspace&, T) const = delete;

    // Vector-Jacobian product. Multiple outputs can refer to the same node.
    void reverse(Workspace& w, const double* seeds, Index count) const {
        beginReverse(w);
        if (!seeds || count != outputCount()) throw std::invalid_argument("Wrong seed buffer or count");
        std::fill(w.adjoints_.begin(), w.adjoints_.end(), 0.0);
        Index stop = 0;
        for (Index i = 0; i < count; ++i) {
            const auto root = program_->outputs[i];
            const auto seed = detail::inputValue(seeds[i]);
            auto& d = w.adjoints_[root];
            d = detail::checked(d + seed);
            if (seed != 0.0) stop = (std::max)(stop, root + 1);
        }
        propagate(w, stop);
    }
    void reverse(Workspace& w, std::initializer_list<double> seeds) const {
        reverse(w, seeds.begin(), seeds.size());
    }
    void reverse(Workspace& w, const std::vector<double>& seeds) const {
        reverse(w, seeds.data(), seeds.size());
    }
};

} // namespace adjointforge
