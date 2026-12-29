#include <adjointforge/serialization.hpp>
#include <adjointforge/optimize.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;
namespace wire = af::detail::archive;
using Bytes = std::vector<std::uint8_t>;

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("Graph archive check failed");
}

template<class Error = std::invalid_argument>
void reject(const Bytes& bytes, af::DeserializeLimits limits = {}) {
    try {
        (void)af::deserialize(bytes, limits);
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Invalid graph archive accepted");
}

void checksum() {
    const Bytes digits{'1','2','3','4','5','6','7','8','9'};
    require(wire::checksum(nullptr, 0) == 0);
    require(wire::checksum(digits.data(), digits.size()) == 0xcbf43926u);
    // Compare every prefix against the bit-at-a-time recurrence. Vary
    // alignment, word boundaries and all four possible tail lengths.
    Bytes data(1027);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<std::uint8_t>(i*113 + i/7);
    for (std::size_t offset = 0; offset < 4; ++offset) {
        std::uint32_t expected = 0xffffffffu;
        for (std::size_t i = offset; i < data.size(); ++i) {
            expected ^= data[i];
            for (int bit = 0; bit < 8; ++bit)
                expected = (expected >> 1) ^ ((expected & 1u) ? 0xedb88320u : 0u);
            require(wire::checksum(data.data()+offset, i+1-offset) == ~expected);
        }
    }
}

template<class Error, class F>
void rejectsBuffer(F operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Invalid graph buffer accepted");
}

void buffers() {
    af::Recorder r;
    const auto x = r.input();
    const auto f = r.finalize({x*x, -0.0, x});
    const auto ref = af::serialize(f);
    const auto size = af::serializedSize(f);
    require(size == ref.size());
    Bytes data(size+11, 0xa5);
    auto* out = data.data()+1;
    rejectsBuffer<std::invalid_argument>([&] { af::serializeInto(f, nullptr, size); });
    rejectsBuffer<std::invalid_argument>([&] { af::deserializeFrom(nullptr, size); });
    rejectsBuffer<std::length_error>([&] { af::serializeInto(f, out, size-1); });
    const auto huge = (std::numeric_limits<std::uint64_t>::max)();
    rejectsBuffer<std::length_error>([&] { af::serializeInto(f, out, huge); });
    rejectsBuffer<std::length_error>([&] { af::deserializeFrom(out, huge); });
    require(data == Bytes(size+11, 0xa5));

    const auto n = af::serializeInto(f, out, data.size()-1);
    require(n == size && std::equal(ref.begin(), ref.end(), out));
    require(data.front() == 0xa5 && std::all_of(out+n, out+size+10,
                                            [](std::uint8_t b) { return b == 0xa5; }));
    rejectsBuffer<std::invalid_argument>([&] { af::deserializeFrom(out, size+1); });
    rejectsBuffer<std::invalid_argument>([&] { af::deserializeFrom(out, size-1); });
    rejectsBuffer<std::length_error>([&] { af::deserializeFrom(out, size, {4,1,3,size-1}); });
    // A length that would truncate to the correct size on Win32.
    rejectsBuffer<std::length_error>([&] { af::deserializeFrom(out, (1ull << 32) + size); });
    auto copy = af::deserializeFrom(out, size, {4,1,3,size});
    std::fill(data.begin(), data.end(), 0);
    require(af::serialize(copy) == ref);
}

void v1Fixture() {
    // One product returned twice. Fixed little-endian v1 bytes and CRC-32
    // calculated independently, including the duplicate output IDs.
    const Bytes fixture{
        'A','F','G','R', 1,0,0,0, 1,0,0,0, 3,0,0,0, 2,0,0,0,
        0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
        1,0,0,0, 0,0,0,0, 0,0,4,0xc0, 0,0,0,0,
        5,0,2,0, 0,0,0,0, 1,0,0,0, 0,0,0,0,
        2,0,0,0, 2,0,0,0, 0x5d,0x76,0xde,0x01
    };
    af::Recorder recorder;
    const auto x = recorder.input();
    const auto y = x * -2.5;
    require(af::serialize(recorder.finalize({y, y})) == fixture);
    const auto f = af::deserialize(fixture, {3, 1, 2, fixture.size()});
    auto w = f.createWorkspace();
    w.setInputs({3.0});
    f.forward(w);
    f.reverse(w, {2.0, -0.5});
    require(w.value(0) == -7.5 && w.value(1) == -7.5 && w.gradient(0) == -3.75);
    reject<std::length_error>(fixture, {2, 1, 2, fixture.size()});
    reject<std::length_error>(fixture, {3, 0, 2, fixture.size()});
    reject<std::length_error>(fixture, {3, 1, 1, fixture.size()});
    reject<std::length_error>(fixture, {3, 1, 2, fixture.size() - 1});
}

void roundTrip(const af::Function& f, const std::vector<double>& inputs) {
    const auto bytes = af::serialize(f);
    Bytes raw(bytes.size(), 0xff);
    require(af::serializeInto(f, raw.data(), raw.size()) == raw.size() && raw == bytes);
    const auto copy = af::deserialize(bytes);
    require(af::serialize(copy) == bytes);
    require(copy.inputCount() == f.inputCount() && copy.outputCount() == f.outputCount());
    require(copy.nodeCount() == f.nodeCount());
    auto a = f.createWorkspace();
    auto b = copy.createWorkspace();
    require(!copy.accepts(a));
    a.setInputs(inputs);
    b.setInputs(inputs);
    f.forward(a);
    copy.forward(b);
    for (std::size_t k = 0; k < f.outputCount(); ++k) {
        require(a.value(k) == b.value(k) && std::signbit(a.value(k)) == std::signbit(b.value(k)));
        f.reverse(a, k);
        copy.reverse(b, k);
        for (std::size_t i = 0; i < inputs.size(); ++i)
            require(a.gradient(i) == b.gradient(i));
    }
}

void allOperations() {
    af::Recorder r;
    const auto x = r.input();
    const auto c = r.constant(1.25);
    const auto y = r.input();
    r.input(); // Unused inputs keep their positions.
    const auto f = r.finalize({
        -x, af::exp(x), af::log(x), af::sqrt(x), af::expm1(x), af::log1p(x),
        af::sin(x), af::cos(x), af::tan(x), af::atan(x), af::sinh(x), af::cosh(x),
        af::tanh(x), af::abs(x), af::erf(x), af::erfc(x), af::normal_pdf(x), af::normal_cdf(x),
        x+y, x-y, x*y, x/y, af::fma(x,y,c), af::pow(x,y), af::atan2(x,y), af::hypot(x,y),
        (af::min)(x,y), (af::max)(x,y), af::select(x < y, x, y), af::select(x <= y, x, y),
        af::select(x == y, x, y), af::select(x != y, x, y), af::select(x > y, x, y),
        af::select(x >= y, x, y), af::select(c > 0.0, x, y), c, y, x, y
    });
    roundTrip(f, {0.5, 1.5, -2.0});
    roundTrip(af::optimize(f), {1.5, 0.5, 0.0});
    af::Recorder literals;
    roundTrip(literals.finalize({-0.0, 0.0, (std::numeric_limits<double>::max)(),
                                std::numeric_limits<double>::denorm_min()}), {});
}

void literalOutputs() {
    af::Recorder r;
    auto c = r.constant(2.0);
    auto x = r.input();
    auto square = af::pow(x, c);
    (void)af::log(-c); // Dead operation between selected outputs.
    auto z = r.input();
    auto total = square + z;
    (void)r.input(); // Declared later, still part of the signature.
    const std::vector<af::Scalar> outputs{-0.0, total, 0.0, x, -0.0, square, total};
    const auto original = af::serialize(r.finalize(outputs));
    const auto bound = af::serialize(r.finalize({
        r.constant(-0.0), total, r.constant(0.0), x, r.constant(-0.0), square, total}));
    require(original == bound && af::serialize(r.finalize(outputs)) == original);

    const auto loaded = af::deserialize(original);
    require(af::serialize(loaded) == original && loaded.inputCount() == 3 && loaded.nodeCount() == 9);
    auto w = loaded.createWorkspace();
    w.setInputs({-3, 5, 7});
    loaded.forward(w);
    require(std::signbit(w.value(0)) && !std::signbit(w.value(2)) && std::signbit(w.value(4)));
    require(w.value(1) == 14 && w.value(3) == -3 && w.value(5) == 9 && w.value(6) == 14);
    loaded.reverse(w, {0, 1, 0, 1, 0, 0, 2});
    require(w.gradient(0) == -17 && w.gradient(1) == 3 && w.gradient(2) == 0);

    const auto passive = af::deserialize(af::serialize(r.finalize({4.0, -0.0, 4.0})));
    require(passive.inputCount() == 3 && passive.nodeCount() == 6);
    auto p = passive.createWorkspace();
    p.setInputs({-3, 5, 7});
    passive.forward(p);
    passive.reverse(p);
    require(p.value() == 4 && std::signbit(p.value(1)) && p.value(2) == 4 &&
            p.gradient(0) == 0 && p.gradient(1) == 0 && p.gradient(2) == 0);
}

void malformed() {
    af::Recorder r;
    const auto x = r.input();
    const auto c = r.constant(2.0);
    const auto root = af::sqrt(x);
    const auto power = af::pow(x, c);
    const auto cond = x < c;
    const auto bytes = af::serialize(r.finalize(af::select(cond, root, power)));
    constexpr std::size_t input = 20, literal = 36, unary = 52, binary = 68;
    constexpr std::size_t comparison = 84, choose = 100, output = 116;
    require(bytes.size() == output + 8);

    auto bad = bytes;
    bad.push_back(0);
    reject(bad);
    while (!bad.empty()) {
        bad.pop_back();
        if (bad.size() != bytes.size()) reject(bad);
    }
    for (std::size_t i = input; i < bytes.size(); ++i) {
        bad = bytes;
        bad[i] ^= 0x80;
        reject(bad);
    }

    // Recompute the checksum to exercise structural checks independently.
    auto patch = [&](std::size_t offset, std::uint32_t value, bool word = false) {
        auto b = bytes;
        if (word) wire::put(b.data() + offset, value);
        else b.at(offset) = static_cast<std::uint8_t>(value);
        const auto n = b.size() - 4;
        wire::put(b.data() + n, wire::checksum(b.data(), n));
        return b;
    };
    reject(patch(0, 0));
    reject(patch(4, 2));
    reject(patch(8, 7));
    reject(patch(12, 0));
    reject(patch(16, 0));
    reject<std::length_error>(patch(12, 0xffffffffu, true));
    reject<std::length_error>(patch(16, 0xffffffffu, true));
    // 32-bit multiplication would wrap to the size of the original.
    af::DeserializeLimits wide;
    wide.maxNodes = wide.maxOutputs = (std::numeric_limits<std::size_t>::max)();
    reject(patch(12, 0x10000006u, true), wide);
    reject(patch(16, 0x40000001u, true), wide);

    reject(patch(input, 1));                  // missing input
    reject(patch(input + 3, 1));              // reserved byte
    reject(patch(input + 4, 1));              // unexpected operand
    reject(patch(literal, 0));                // misplaced input
    reject(patch(literal + 1, 1));            // unexpected subtag
    reject(patch(literal + 8, 0x7ff00000u, true)); // infinity
    reject(patch(literal + 8, 0x7ff00001u, true)); // signaling NaN
    reject(patch(literal + 12, 1));
    reject(patch(unary, 255));
    reject(patch(unary + 1, 18));
    reject(patch(unary + 2, 2));
    reject(patch(unary + 4, 2));              // self-reference
    reject(patch(unary + 8, 1));
    reject(patch(binary + 1, 5));
    reject(patch(binary + 8, 4));             // forward reference
    reject(patch(comparison + 1, 6));
    reject(patch(choose + 4, 0));             // input as predicate
    reject(patch(choose + 4, 1));             // 2.0 as predicate
    reject(patch(choose + 8, 4));             // predicate as a value
    reject(patch(choose + 12, 5));
    reject(patch(output, 4));                 // predicate as output
    reject(patch(output, 6));                 // out of range
    reject(patch(output, 0));                 // unreachable non-inputs
    reject(patch(choose + 8, 3));             // interior unary node is dead
}
} // namespace

int main() {
    checksum();
    buffers();
    v1Fixture();
    allOperations();
    literalOutputs();
    malformed();
}
