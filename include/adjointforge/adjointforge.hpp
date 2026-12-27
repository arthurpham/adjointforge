#pragma once

#include "function.hpp"
#include "operations.hpp"

namespace adjointforge {

class Tape {
    std::shared_ptr<detail::Graph> graph_ = std::make_shared<detail::Graph>();

    Function snapshot(const Scalar* outputs, detail::Index count) const {
        if (!count) throw std::invalid_argument("Select at least one output");
        std::vector<detail::Index> ids;
        ids.reserve(count);
        // Materialize passive outputs in a private copy only when needed.
        // Taking a snapshot must never grow the original recording.
        std::unique_ptr<detail::Graph> copy;
        for (detail::Index i = 0; i < count; ++i) {
            const auto& output = outputs[i];
            if (output.graph_ && output.graph_ != graph_)
                throw std::invalid_argument("Different recordings");
            if (!output.graph_ && !copy) copy = std::make_unique<detail::Graph>(*graph_);
            ids.push_back(output.slot(copy ? *copy : *graph_));
        }
        return Function(std::make_shared<const detail::Program>(copy ? *copy : *graph_,
                                                                std::move(ids)));
    }

public:
    using Var = Scalar;
    struct Result {
        double value;
        std::vector<double> gradient;
    };

    Tape() = default;
    Tape(const Tape&) = delete;
    Tape& operator=(const Tape&) = delete;

    Var input() {
        auto id = graph_->append({detail::Op::input, graph_->inputs});
        ++graph_->inputs;
        return {graph_, id};
    }

    Var constant(double value) {
        return {graph_, graph_->append({detail::Op::constant, 0, 0, detail::inputValue(value)})};
    }

    Function finalize(const Var& output) const { return snapshot(&output, 1); }
    Function finalize(std::initializer_list<Var> outputs) const {
        return snapshot(outputs.begin(), outputs.size());
    }
    Function finalize(const std::vector<Var>& outputs) const {
        return snapshot(outputs.data(), outputs.size());
    }

    // Compatibility path for one-off evaluations. For repeated evaluations,
    // finalize once and prepare a workspace outside the hot loop.
    Result evaluate(const Var& output, const std::vector<double>& inputs) const {
        const auto f = finalize(output);
        auto w = f.createWorkspace();
        w.setInputs(inputs);
        f.forward(w);
        f.reverse(w);
        Result result{w.value(), std::vector<double>(f.inputCount())};
        for (detail::Index i = 0; i < f.inputCount(); ++i)
            result.gradient[i] = w.gradient(i);
        return result;
    }
};

using Recorder = Tape;

} // namespace adjointforge
