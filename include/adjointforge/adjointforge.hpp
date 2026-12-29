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
        // Number literal outputs after the recording. Only the compacted
        // snapshot needs storage for them, even with interleaved outputs.
        const auto size = graph_->nodes.size();
        std::vector<double> literals;
        for (detail::Index i = 0; i < count; ++i) {
            const auto& output = outputs[i];
            if (output.graph_ && output.graph_ != graph_)
                throw std::invalid_argument("Different recordings");
            if (output.graph_) {
                ids.push_back(output.id_);
            } else {
                if (literals.size() >= detail::Slot::limit - size)
                    throw std::length_error("Graph node limit reached");
                ids.push_back(size + literals.size());
                literals.push_back(output.literal_);
            }
        }
        return Function(std::make_shared<const detail::Program>(*graph_, std::move(ids), literals));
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

    // Count recording nodes before pruning or folding. Handles use indices,
    // so growing the buffer also preserves previously returned Scalars.
    std::size_t nodeCount() const noexcept { return graph_->nodes.size(); }
    std::size_t nodeCapacity() const noexcept { return graph_->nodes.capacity(); }
    void reserveNodes(std::uint64_t count) {
        if (count > detail::Slot::limit || count > graph_->nodes.max_size())
            throw std::length_error("Recording capacity exceeds graph size limit");
        graph_->nodes.reserve(static_cast<std::size_t>(count));
    }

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
