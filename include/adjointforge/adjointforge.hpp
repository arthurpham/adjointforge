#pragma once

#include "function.hpp"
#include "operations.hpp"

namespace adjointforge {

class Tape {
    std::shared_ptr<detail::Graph> graph_ = std::make_shared<detail::Graph>();

    struct Selection {
        std::vector<detail::Index> ids;
        std::vector<double> literals;
    };

    Selection selectOutputs(const Scalar* outputs, detail::Index count) const {
        if (!count) throw std::invalid_argument("Select at least one output");
        Selection result;
        auto& ids = result.ids;
        auto& literals = result.literals;
        ids.reserve(count);
        // Number literal outputs after the recording. Only the compacted
        // snapshot needs storage for them, even with interleaved outputs.
        const auto size = graph_->nodes.size();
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
        return result;
    }

    Function snapshot(const Scalar* outputs, detail::Index count) const {
        auto result = selectOutputs(outputs, count);
        return Function(std::make_shared<const detail::Program>(
            *graph_, std::move(result.ids), result.literals));
    }

    Function consume(const Scalar* outputs, detail::Index count) {
        auto result = selectOutputs(outputs, count);
        auto next = std::make_shared<detail::Graph>();
        auto program = std::make_shared<const detail::Program>(
            detail::Program::Consume{}, *graph_, std::move(result.ids), result.literals);
        graph_.swap(next);
        next->rules.clear();
        return Function(std::move(program));
    }

    std::vector<Scalar> recordCall(const Function& f, const Scalar* args, detail::Index count) {
        const auto& src = *f.program_;
        if (count != src.inputs) throw std::invalid_argument("Wrong number of function arguments");
        detail::Index literals = 0;
        for (detail::Index i = 0; i < count; ++i) {
            if (!args[i].graph_) ++literals;
            else if (args[i].graph_ != graph_) throw std::invalid_argument("Different recordings");
        }
        auto& dst = graph_->nodes;
        const auto original = dst.size();
        const auto limit = (std::min)(detail::Slot::limit, dst.max_size());
        if (src.nodes.size() - count + literals > limit - original)
            throw std::length_error("Graph node limit reached");

        std::vector<Scalar> results;
        results.reserve(src.outputs.size());
        std::vector<detail::Slot> bindings;
        if (literals) bindings.reserve(count);
        std::vector<const detail::CustomRule*> added;
        added.reserve(src.rules.size());
        try {
            for (const auto& entry : src.rules)
                if (graph_->rules.try_emplace(entry.first, entry.second).second)
                    added.push_back(entry.first);
            if (literals) {
                for (detail::Index i = 0; i < count; ++i)
                    bindings.emplace_back(args[i].slot(*graph_));
            }

            // Inputs come first in every finalized program. Its entire body
            // moves by one offset, so there is no per-node remapping table.
            const auto body = dst.size();
            auto remap = [&](detail::Index id) -> detail::Index {
                if (id >= count) return body + (id - count);
                if (literals) return bindings[id];
                return args[id].id_;
            };
            const auto* begin = src.nodes.data();
            dst.insert(dst.end(), begin + count, begin + src.nodes.size());
            for (auto i = body; i < dst.size(); ++i) {
                auto& node = dst[i];
                node.active = false; // Rebuilt on finalization after substitution.
                detail::Program::operands(node, [&](detail::Slot& id) { id = remap(id); });
            }
            for (auto id : src.outputs) results.push_back(Scalar(graph_, remap(id)));
        } catch (...) {
            while (dst.size() > original) dst.pop_back();
            for (const auto* key : added) graph_->rules.erase(key);
            throw;
        }
        return results;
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

    // Inline a reusable function into this recording. No replay or
    // callbacks run here. Unused outputs can be pruned at finalization.
    std::vector<Var> call(const Function& f, std::initializer_list<Var> args) {
        return recordCall(f, args.begin(), args.size());
    }
    std::vector<Var> call(const Function& f, const std::vector<Var>& args) {
        return recordCall(f, args.data(), args.size());
    }

    Function finalize(const Var& output) const { return snapshot(&output, 1); }
    Function finalize(std::initializer_list<Var> outputs) const {
        return snapshot(outputs.begin(), outputs.size());
    }
    Function finalize(const std::vector<Var>& outputs) const {
        return snapshot(outputs.data(), outputs.size());
    }

    // Hand off the node storage and start a fresh recording. Successful
    // calls retire all active handles belonging to the previous recording.
    Function finalizeAndReset(const Var& output) { return consume(&output, 1); }
    Function finalizeAndReset(std::initializer_list<Var> outputs) {
        return consume(outputs.begin(), outputs.size());
    }
    Function finalizeAndReset(const std::vector<Var>& outputs) {
        return consume(outputs.data(), outputs.size());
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
