#include "custom_model.hpp"
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/registry.hpp>
#include <algorithm>
#include <future>
#include <memory>

namespace {
using namespace custom_test;
using Bytes = std::vector<std::uint8_t>;
using Invalid = std::invalid_argument;
constexpr std::uint32_t unary = 0xf1020304u, binary = 112;

// Independently encoded v2 file. One input, u(x), q(u(x),x), two
// ordered outputs and CRC-32. No native object representation is stored.
const Bytes fixture{
    'A','F','G','R',2,0,0,0,1,0,0,0,3,0,0,0,2,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    11,0,1,0,0,0,0,0,0,0,0,0,4,3,2,241,
    11,0,2,0,1,0,0,0,0,0,0,0,112,0,0,0,
    2,0,0,0,1,0,0,0,38,62,157,84
};

void roundTrip() {
    const auto u = curve();
    const auto q = quadratic();
    af::Recorder r;
    const auto x = r.input(), c = u(x);
    const auto f = r.finalize({q(c,x), c});
    af::CustomRegistry producer;
    producer.bind(unary, u);
    rejects<Invalid>([&] { (void)producer.serialize(f); });
    Bytes raw(fixture.size()+2, 0xff);
    auto* data = raw.data()+1;
    const auto n = af::serializedSize(f);
    check(n == fixture.size(), "Registered graph size");
    rejects<Invalid>([&] { producer.serializeInto(f, data, n); });
    rejects<Invalid>([&] { af::serializeInto(f, data, n); });
    producer.bind(binary, q);
    rejects<Invalid>([&] { producer.deserializeFrom(nullptr, n); });
    rejects<Invalid>([&] { producer.serializeInto(f, nullptr, n); });
    rejects<std::length_error>([&] { producer.serializeInto(f, data, n-1); });
    check(raw == Bytes(n+2, 0xff), "Changed destination on invalid input");
    check(producer.serializeInto(f, data, n+1) == n && raw.front() == 0xff && raw.back() == 0xff &&
          std::equal(fixture.begin(), fixture.end(), data), "Reused nonzero buffer");
    rejects<std::length_error>([&] { producer.deserializeFrom(data, n, {3,1,2,n-1}); });
    rejects<Invalid>([&] { producer.deserializeFrom(data, n+1); });
    const auto fromBuffer = producer.deserializeFrom(data, n);
    std::fill(raw.begin(), raw.end(), 0);
    check(producer.serialize(fromBuffer) == fixture, "Retained archive buffer");
    check(producer.serialize(f) == fixture, "Version 2 wire fixture");
    rejects<Invalid>([&] { (void)af::serialize(f); });
    rejects<Invalid>([&] { (void)af::deserialize(fixture); });

    // A separate application instantiates its own rules in a different
    // order. The returned function retains only those used by the file.
    const auto restored = [] {
        af::CustomRegistry reader;
        reader.bind(17, curve(7));
        reader.bind(binary, quadratic());
        reader.bind(unary, curve());
        auto g = reader.deserialize(fixture);
        check(g.customFunctionCount() == 2 && reader.size() == 3, "Unexpected rule count");
        check(reader.serialize(af::optimize(g)) == fixture, "Re-encoded v2 graph");
        return g;
    }();
    rejects<Invalid>([&] { (void)producer.serialize(restored); });
    auto w = restored.createWorkspace();
    w.setInputs({2});
    restored.forward(w);
    restored.reverse(w);
    check(w.value() == 56 && w.value(1) == 4 && w.gradient(0) == 70, "Rebound derivatives");
    af::CheckpointPlan plan(restored, 1);
    auto h = plan.createHvpWorkspace();
    Data g(1), p(1);
    check(plan.evaluateHvp(h, {2}, {2}, g, p) == 56 && g[0] == 70 && p[0] == 116,
          "Rebound second order");

    const auto ordinary = r.finalize({x*x, -0.0, x});
    const auto saved = af::serialize(ordinary);
    Bytes v1(saved.size(), 0xff);
    check(producer.serializeInto(ordinary, v1.data(), v1.size()) == v1.size() && v1 == saved &&
          af::serialize(producer.deserializeFrom(v1.data(),v1.size())) == saved, "Registry v1 buffer");
    check(producer.serialize(ordinary) == saved &&
          af::serialize(producer.deserialize(saved)) == saved, "Registry changed v1 graph");
    const auto folded = af::optimize(r.finalize(q(r.constant(2), r.constant(1))));
    check(producer.serialize(folded) == af::serialize(folded), "Folded call still needed a binding");
}

void ownership() {
    std::weak_ptr<double> called, dead;
    {
        const auto f = [&] {
            auto a = std::make_shared<double>(0), b = std::make_shared<double>(0);
            called = a;
            dead = b;
            auto counted = [](const auto& calls) {
                return af::CustomUnary([calls](double x) { ++*calls; return x; },
                                       [](double) { return 1.; });
            };
            const auto one = counted(a), copy = one;
            af::CustomRegistry r;
            rejects<Invalid>([&] { r.bind(0, one); });
            rejects<Invalid>([&] { r.bind(0x100000000ull, one); });
            r.bind(unary, one);
            rejects<Invalid>([&] { r.bind(unary, quadratic()); });
            rejects<Invalid>([&] { r.bind(19, copy); });
            r.bind(binary, quadratic());
            r.bind(0xffffffffu, counted(b));
            af::CustomRegistry assigned;
            assigned = r;
            auto model = assigned.deserialize(fixture);
            check(assigned.size() == 3 && assigned.serialize(model) == fixture && !*a && !*b,
                  "Registration or graph I/O invoked callbacks");
            return model;
        }();
        check(!called.expired() && dead.expired(), "Unexpected binding ownership");
        auto w = f.createWorkspace();
        w.setInputs({3});
        f.forward(w);
        check(*called.lock() == 1 && w.value() == 72, "Rebound custom operation lost capture");
    }
    check(called.expired(), "Unused callback retained");
}

void malformed() {
    namespace wire = af::detail::archive;
    af::CustomRegistry registry;
    rejects<Invalid>([&] { registry.deserialize(fixture); });
    registry.bind(unary, curve());
    rejects<Invalid>([&] { registry.deserialize(fixture); });
    registry.bind(binary, quadratic());
    af::CustomRegistry wrong;
    wrong.bind(unary, quadratic());
    wrong.bind(binary, quadratic());
    rejects<Invalid>([&] { wrong.deserialize(fixture); });

    auto bad = [&](Bytes bytes, Index offset, std::uint8_t value) {
        bytes.at(offset) = value;
        const auto n = bytes.size()-4;
        wire::put(bytes.data()+n, wire::checksum(bytes.data(),n));
        rejects<Invalid>([&] { registry.deserialize(bytes); });
    };
    bad(fixture,4,1);       // v1 cannot introduce custom operations
    bad(fixture,4,3);
    bad(fixture,20,11);     // input position
    bad(fixture,37,1);      // reserved subtag
    bad(fixture,38,2);      // arity
    bad(fixture,39,1);      // reserved byte
    bad(fixture,40,1);      // self-reference
    bad(fixture,44,1);      // unused unary operand
    bad(fixture,48,3);      // unknown unary ID
    bad(fixture,56,2);      // binary first operand
    bad(fixture,60,2);      // binary second operand
    bad(fixture,64,0);      // zero ID
    bad(fixture,68,1);      // unreachable binary node
    for (Index n = 0; n < fixture.size(); ++n) {
        Bytes shorter(fixture.begin(), fixture.begin()+n);
        rejects<Invalid>([&] { registry.deserialize(shorter); });
    }
    auto corrupt = fixture;
    corrupt.back() ^= 1;
    rejects<Invalid>([&] { registry.deserialize(corrupt); });
    rejects<std::length_error>([&] { registry.deserialize(fixture, {2,1,2,80}); });
    rejects<std::length_error>([&] { registry.deserialize(fixture, {3,1,2,79}); });

    af::Recorder r;
    const auto x = r.input();
    bad(af::serialize(r.finalize(x)),4,2); // v2 needs a registered call
    const auto test = x < 1;
    const auto operation = curve();
    registry.bind(1, operation);
    const auto bytes = registry.serialize(r.finalize({af::select(test, x, 0), operation(x)}));
    // Operations are input, literal, compare, literal, select, custom.
    bad(bytes,20+5*16+4,2); // comparison used as a numeric argument
}

void concurrentRead() {
    af::CustomRegistry r;
    r.bind(binary, quadratic());
    r.bind(unary, curve());
    const auto checkRead = [&r] {
        for (Index i = 0; i < 128; ++i)
            check(r.serialize(r.deserialize(fixture)) == fixture, "Concurrent registry read");
    };
    auto second = std::async(std::launch::async, checkRead);
    checkRead();
    second.get();
}
} // namespace

int main() {
    roundTrip();
    ownership();
    malformed();
    concurrentRead();
}
