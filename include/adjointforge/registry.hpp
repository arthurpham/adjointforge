#pragma once

#include "custom.hpp"
#include "serialization.hpp"
#include <map>

namespace adjointforge {

// Application-owned bindings for portable graphs. Each ID must identify
// the same rule, derivatives and captured parameters on all hosts.
// Bind before sharing a registry, then use its const operations concurrently.
class CustomRegistry {
    using Byte = std::uint8_t;
    using Id = std::uint32_t;
    using Rule = std::shared_ptr<const detail::CustomRule>;
    struct Binding { Rule rule; Byte arity; };

    static constexpr Id format = 2;
    static constexpr Byte customTag = 11;
    std::map<Id, Binding> bindings_;
    std::map<const detail::CustomRule*, Id> ids_;

    void insert(std::uint64_t id, const Rule& rule, Byte arity) {
        if (!id || id > (std::numeric_limits<Id>::max)())
            throw std::invalid_argument("Expected a nonzero 32-bit rule ID");
        const auto key = static_cast<Id>(id);
        if (ids_.count(rule.get())) throw std::invalid_argument("Rule already registered");
        const auto entry = bindings_.emplace(key, Binding{rule, arity});
        if (!entry.second) throw std::invalid_argument("Rule ID already registered");
        try {
            ids_.emplace(rule.get(), key);
        } catch (...) {
            bindings_.erase(entry.first);
            throw;
        }
    }

    void write(Byte* p, const detail::Node& n) const {
        namespace wire = detail::archive;
        if (n.op != detail::Op::custom) return wire::writeNode(p, n);
        const auto id = ids_.at(n.rule);
        p[0] = customTag;
        p[2] = bindings_.at(id).arity;
        wire::put(p + 4, static_cast<Id>(n.a));
        if (p[2] == 2) wire::put(p + 8, static_cast<Id>(n.b));
        wire::put(p + 12, id);
    }

    detail::Node read(const Byte* p, detail::Graph& graph) const {
        namespace wire = detail::archive;
        if (p[0] != customTag) return wire::readNode(p, graph);
        const auto index = graph.nodes.size();
        const auto rule = bindings_.find(wire::get(p + 12));
        if (rule == bindings_.end()) throw std::invalid_argument("Unknown custom rule ID");
        const auto& binding = rule->second;
        if (index < graph.inputs || p[1] || p[2] != binding.arity || p[3])
            throw std::invalid_argument("Invalid custom operation layout");
        const auto a = wire::get(p + 4), b = wire::get(p + 8);
        const auto valid = [&](Id arg) {
            return arg < index && graph.nodes[arg].op != detail::Op::compare;
        };
        if (!valid(a) || (binding.arity == 1 ? b != 0 : !valid(b)))
            throw std::invalid_argument("Invalid custom operand");
        detail::Node n{detail::Op::custom, a, binding.arity == 1 ? a : b};
        n.rule = binding.rule.get();
        graph.rules.try_emplace(n.rule, binding.rule);
        return n;
    }

    void requireBindings(const Function& f) const {
        for (const auto& entry : f.program_->rules)
            if (!ids_.count(entry.first)) throw std::invalid_argument("Unregistered custom function");
    }

    void encode(const Function& f, Byte* data) const {
        detail::archive::writeProgram(*f.program_, format, data,
            [&](Byte* p, const detail::Node& n) { write(p, n); });
    }

public:
    CustomRegistry() = default;
    CustomRegistry(const CustomRegistry&) = default;
    CustomRegistry(CustomRegistry&&) = default;
    CustomRegistry& operator=(CustomRegistry other) noexcept {
        bindings_.swap(other.bindings_);
        ids_.swap(other.ids_);
        return *this;
    }

    void bind(std::uint64_t id, const CustomUnary& function) { insert(id, function.rule_, 1); }
    void bind(std::uint64_t id, const CustomBinary& function) { insert(id, function.rule_, 2); }
    std::size_t size() const noexcept { return bindings_.size(); }

    // Built-in graphs retain their ordinary version 1 representation.
    std::vector<std::uint8_t> serialize(const Function& f) const {
        if (!f.customFunctionCount()) return adjointforge::serialize(f);
        requireBindings(f);
        std::vector<Byte> bytes(serializedSize(f));
        encode(f, bytes.data());
        return bytes;
    }

    std::size_t serializeInto(const Function& f, Byte* data, std::uint64_t capacity) const {
        if (!f.customFunctionCount()) return adjointforge::serializeInto(f, data, capacity);
        requireBindings(f);
        const auto required = serializedSize(f);
        detail::archive::prepare(data, capacity, required);
        encode(f, data);
        return required;
    }

    Function deserializeFrom(const Byte* data, std::uint64_t count,
                             DeserializeLimits limits = {}) const {
        namespace wire = detail::archive;
        const wire::Source source{data, count, limits};
        if (source.format == wire::version)
            return Function(wire::readProgram(source, wire::version, wire::readNode));
        auto program = wire::readProgram(source, format,
            [&](const Byte* p, detail::Graph& graph) { return read(p, graph); });
        if (program->rules.empty()) throw std::invalid_argument("Expected a custom operation");
        return Function(std::move(program));
    }

    Function deserialize(const std::vector<std::uint8_t>& bytes, DeserializeLimits limits = {}) const {
        return deserializeFrom(bytes.data(), bytes.size(), limits);
    }
};

} // namespace adjointforge
