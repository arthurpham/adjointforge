#pragma once

#include "adjointforge.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace adjointforge {

struct DeserializeLimits {
    std::size_t maxNodes = 1'000'000;
    std::size_t maxInputs = 1'000'000;
    std::size_t maxOutputs = 1'000'000;
    std::size_t maxBytes = 64u * 1024u * 1024u;
};

namespace detail::archive {

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "AdjointForge graph files require IEEE 754 binary64");

using Byte = std::uint8_t;
inline constexpr std::uint32_t magic = 0x52474641u; // AFGR, little endian
inline constexpr std::uint32_t version = 1;
inline constexpr Index header = 20, record = 16, trailer = 4;

// Positions in these tables are permanent v1 wire tags. Never serialize
// enum ordinals, native struct layouts, addresses or executable state.
inline constexpr Op operations[] = {
    Op::input, Op::constant, Op::unary, Op::add, Op::sub, Op::mul, Op::div,
    Op::binary, Op::compare, Op::choose, Op::fused
};
inline constexpr Unary unary[] = {
    Unary::neg, Unary::exp, Unary::log, Unary::sqrt, Unary::expm1, Unary::log1p,
    Unary::sin, Unary::cos, Unary::tan, Unary::atan, Unary::sinh, Unary::cosh,
    Unary::tanh, Unary::abs, Unary::erf, Unary::erfc, Unary::normal_pdf, Unary::normal_cdf
};
inline constexpr Binary binary[] = {
    Binary::power, Binary::angle, Binary::hypotenuse, Binary::minimum, Binary::maximum
};
inline constexpr Comparison comparisons[] = {
    Comparison::lt, Comparison::le, Comparison::eq, Comparison::ne, Comparison::gt, Comparison::ge
};

template<class T, Index N>
inline Byte tag(T value, const T (&table)[N]) {
    static_assert(N <= 256);
    for (Index i = 0; i < N; ++i)
        if (table[i] == value) return static_cast<Byte>(i);
    throw std::invalid_argument("Unsupported graph operation");
}

template<class T, Index N>
inline T decode(Byte code, const T (&table)[N]) {
    if (code >= N) throw std::invalid_argument("Unknown graph operation tag");
    return table[code];
}

inline Byte arity(const Node& n) noexcept {
    if (n.op == Op::input || n.op == Op::constant) return 0;
    if (n.op == Op::unary) return 1;
    return n.ternary() ? 3 : 2;
}

inline std::uint64_t sizeOf(std::uint32_t nodes, std::uint32_t outputs) noexcept {
    return header + record * std::uint64_t{nodes} + 4 * std::uint64_t{outputs} + trailer;
}

inline void put(Byte* p, std::uint32_t value) noexcept {
    for (unsigned i = 0; i < 4; ++i) p[i] = static_cast<Byte>(value >> (8 * i));
}

inline std::uint32_t get(const Byte* p) noexcept {
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i) value |= std::uint32_t{p[i]} << (8 * i);
    return value;
}

// CRC-32/ISO-HDLC detects accidental corruption. Each successive table
// includes the effect of one additional zero byte after the indexed byte.
struct CrcTables {
    std::uint32_t row[4][256]{};

    constexpr CrcTables() noexcept {
        for (std::uint32_t i = 0; i < 256; ++i) {
            auto value = i;
            for (int bit = 0; bit < 8; ++bit)
                value = (value >> 1) ^ ((value & 1u) ? 0xedb88320u : 0u);
            row[0][i] = value;
        }
        for (unsigned j = 1; j < 4; ++j) {
            for (unsigned i = 0; i < 256; ++i) {
                const auto value = row[j-1][i];
                row[j][i] = (value >> 8) ^ row[0][value & 255u];
            }
        }
    }
};

inline constexpr CrcTables crcTables{};

inline std::uint32_t checksum(const Byte* p, Index count) noexcept {
    const auto& t = crcTables.row;
    std::uint32_t crc = 0xffffffffu;
    // get() reads a little-endian word without an alignment requirement.
    while (count >= 4) {
        crc ^= get(p);
        crc = t[3][crc & 255u] ^ t[2][(crc >> 8) & 255u] ^
              t[1][(crc >> 16) & 255u] ^ t[0][crc >> 24];
        p += 4;
        count -= 4;
    }
    for (Index i = 0; i < count; ++i)
        crc = (crc >> 8) ^ t[0][(crc ^ p[i]) & 255u];
    return ~crc;
}

inline void writeNode(Byte* p, const Node& n) {
    // All reserved bytes and unused operands start at zero.
    p[0] = tag(n.op, operations);
    p[2] = arity(n);
    if (n.op == Op::input) return;
    if (n.op == Op::constant) {
        std::uint64_t bits;
        std::memcpy(&bits, &n.literal, sizeof(bits));
        put(p + 4, static_cast<std::uint32_t>(bits));
        put(p + 8, static_cast<std::uint32_t>(bits >> 32));
        return;
    }
    if (n.op == Op::unary) p[1] = tag(n.unary, unary);
    if (n.op == Op::binary) p[1] = tag(n.binary, binary);
    if (n.op == Op::compare) p[1] = tag(n.comparison, comparisons);
    put(p + 4, static_cast<std::uint32_t>(n.a));
    if (p[2] >= 2) put(p + 8, static_cast<std::uint32_t>(n.b));
    if (p[2] == 3) put(p + 12, static_cast<std::uint32_t>(n.c));
}

inline Node readNode(const Byte* p, const Graph& graph) {
    const Index index = graph.nodes.size();
    Node n{decode(p[0], operations)};
    if ((n.op == Op::input) != (index < graph.inputs) || p[2] != arity(n) || p[3])
        throw std::invalid_argument("Invalid graph node layout");
    if (n.op == Op::unary) n.unary = decode(p[1], unary);
    else if (n.op == Op::binary) n.binary = decode(p[1], binary);
    else if (n.op == Op::compare) n.comparison = decode(p[1], comparisons);
    else if (p[1]) throw std::invalid_argument("Unexpected graph operation subtag");

    const std::uint32_t args[] = {get(p + 4), get(p + 8), get(p + 12)};
    if (n.op == Op::constant) {
        const auto bits = (std::uint64_t{args[1]} << 32) | args[0];
        if (args[2] || ((bits >> 52) & 0x7ffu) == 0x7ffu)
            throw std::invalid_argument("Invalid graph constant");
        std::memcpy(&n.literal, &bits, sizeof(bits));
        return n;
    }
    for (Index i = 0; i < 3; ++i) {
        if (i >= p[2]) {
            if (args[i]) throw std::invalid_argument("Unexpected graph operand");
            continue;
        }
        if (args[i] >= index) throw std::invalid_argument("Expected an earlier graph operand");
        const auto& from = graph.nodes[args[i]];
        if (n.op == Op::choose && i == 0) {
            // Optimization can fold a comparison into a literal.
            if (from.op != Op::compare &&
                !(from.op == Op::constant && (from.literal == 0.0 || from.literal == 1.0)))
                throw std::invalid_argument("Invalid selection condition");
        } else if (from.op == Op::compare) {
            throw std::invalid_argument("Unexpected predicate operand");
        }
    }
    n.a = n.op == Op::input ? index : args[0];
    n.b = args[1];
    n.c = args[2];
    return n;
}

// Caller-provided lengths can come from 64-bit files on a 32-bit host.
// Reject unaddressable ranges before narrowing or touching the storage.
inline Index checkedRange(const Byte* data, std::uint64_t size) {
    if (!data) throw std::invalid_argument("Null graph buffer");
    const auto first = reinterpret_cast<std::uintptr_t>(data);
    if (size > static_cast<std::uint64_t>((std::numeric_limits<std::ptrdiff_t>::max)()) ||
        size > (std::numeric_limits<std::uintptr_t>::max)() - first)
        throw std::length_error("Graph buffer exceeds addressable storage");
    return static_cast<Index>(size);
}

inline void prepare(Byte* data, std::uint64_t capacity, Index required) {
    if (checkedRange(data, capacity) < required)
        throw std::length_error("Graph buffer is too small");
    // Match a freshly sized vector for all reserved bytes and unused operands.
    std::memset(data, 0, required);
}

template<class WriteNode>
inline void writeProgram(const Program& program, std::uint32_t format,
                         Byte* data, WriteNode write) {
    auto* p = data;
    put(p, magic);
    put(p + 4, format);
    put(p + 8, static_cast<std::uint32_t>(program.inputs));
    put(p + 12, static_cast<std::uint32_t>(program.nodes.size()));
    put(p + 16, static_cast<std::uint32_t>(program.outputs.size()));
    p += header;
    for (const auto& n : program.nodes) {
        write(p, n);
        p += record;
    }
    for (auto id : program.outputs) {
        put(p, static_cast<std::uint32_t>(id));
        p += 4;
    }
    put(p, checksum(data, static_cast<Index>(p - data)));
}

struct Source {
    const Byte* data;
    Index size;
    std::uint32_t format;
    DeserializeLimits limits;

    Source(const Byte* p, std::uint64_t count, DeserializeLimits bounds) : data(p), limits(bounds) {
        if (count > limits.maxBytes) throw std::length_error("Graph exceeds byte limit");
        size = checkedRange(p, count);
        if (size < header + trailer || get(p) != magic)
            throw std::invalid_argument("Unsupported graph header");
        format = get(p + 4);
    }
};

template<class ReadNode>
inline std::shared_ptr<const Program> readProgram(const Source& bytes, std::uint32_t format,
                                                  ReadNode read) {
    const auto& limits = bytes.limits;
    if (bytes.format != format) throw std::invalid_argument("Unsupported graph version");
    const auto* p = bytes.data;
    const auto inputs = get(p + 8), nodes = get(p + 12), outputs = get(p + 16);
    if (!nodes || inputs > nodes || !outputs) throw std::invalid_argument("Invalid graph counts");
    if (nodes > limits.maxNodes || inputs > limits.maxInputs || outputs > limits.maxOutputs)
        throw std::length_error("Graph exceeds count limits");
    if (sizeOf(nodes, outputs) != bytes.size)
        throw std::invalid_argument("Graph length mismatch");
    const auto payload = bytes.size - trailer;
    if (checksum(p, payload) != get(p + payload))
        throw std::invalid_argument("Graph checksum mismatch");

    // Validate all sizes before reserving either array. Program then rebuilds
    // dependency flags instead of trusting state supplied in the archive.
    detail::Graph graph;
    std::vector<detail::Index> ids;
    if (nodes > graph.nodes.max_size() || outputs > ids.max_size())
        throw std::length_error("Graph exceeds container capacity");
    graph.inputs = inputs;
    graph.nodes.reserve(nodes);
    ids.reserve(outputs);
    p += header;
    for (std::size_t i = 0; i < nodes; ++i, p += record)
        graph.append(read(p, graph));
    for (std::size_t i = 0; i < outputs; ++i, p += 4) {
        const auto id = get(p);
        if (id >= nodes || graph.nodes[id].op == detail::Op::compare)
            throw std::invalid_argument("Invalid graph output");
        ids.push_back(id);
    }
    return std::make_shared<const Program>(Program::Ordered{}, std::move(graph), std::move(ids));
}

} // namespace detail::archive

// Versions 1 and 2 have identical record widths. Size depends only on
// graph dimensions, even when writing requires custom rule bindings.
inline std::size_t serializedSize(const Function& f) {
    namespace wire = detail::archive;
    if (f.nodeCount() > detail::Slot::limit || f.outputCount() > detail::Slot::limit)
        throw std::length_error("Graph exceeds archive field widths");
    const auto size = wire::sizeOf(static_cast<std::uint32_t>(f.nodeCount()),
                                   static_cast<std::uint32_t>(f.outputCount()));
    if (size > static_cast<std::uint64_t>((std::numeric_limits<std::ptrdiff_t>::max)()))
        throw std::length_error("Graph exceeds byte buffer capacity");
    return static_cast<std::size_t>(size);
}

inline std::vector<std::uint8_t> serialize(const Function& f) {
    namespace wire = detail::archive;
    if (f.customFunctionCount())
        throw std::invalid_argument("Custom functions require a registry");
    std::vector<std::uint8_t> bytes(serializedSize(f));
    wire::writeProgram(*f.program_, wire::version, bytes.data(), wire::writeNode);
    return bytes;
}

inline std::size_t serializeInto(const Function& f, std::uint8_t* data, std::uint64_t capacity) {
    namespace wire = detail::archive;
    if (f.customFunctionCount())
        throw std::invalid_argument("Custom functions require a registry");
    const auto required = serializedSize(f);
    wire::prepare(data, capacity, required);
    wire::writeProgram(*f.program_, wire::version, data, wire::writeNode);
    return required;
}

inline Function deserializeFrom(const std::uint8_t* data, std::uint64_t count,
                                DeserializeLimits limits = {}) {
    namespace wire = detail::archive;
    return Function(wire::readProgram({data, count, limits}, wire::version, wire::readNode));
}

inline Function deserialize(const std::vector<std::uint8_t>& bytes, DeserializeLimits limits = {}) {
    return deserializeFrom(bytes.data(), bytes.size(), limits);
}

} // namespace adjointforge
