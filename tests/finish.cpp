#include "custom_model.hpp"
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/registry.hpp>
#include <adjointforge/second_order.hpp>
#include <adjointforge/optimize.hpp>
#include <memory>
#include <random>

namespace {
using namespace custom_test;
using Vars = std::vector<af::Scalar>;

void lifecycle() {
    af::Recorder r, other;
    const auto a = r.input(), b = other.input();
    const auto test = a > 0;
    const auto square = a*a;
    const auto saved = r.finalize(square);
    const auto count = r.nodeCount();
    rejects<std::invalid_argument>([&] { r.finalizeAndReset({}); });
    rejects<std::invalid_argument>([&] { r.finalizeAndReset({a, b}); });
    check(r.nodeCount() == count, "Rejected consume changed recording");
    const auto f = r.finalizeAndReset({square, a, -0.0, square});
    check(r.nodeCount() == 0 && r.nodeCapacity() == 0, "Recorder did not reset");
    const auto x = r.input();
    rejects<std::invalid_argument>([&] { r.finalize(a); });
    rejects<std::invalid_argument>([&] { r.finalizeAndReset(square); });
    rejects<std::invalid_argument>([&] { (void)(a+x); });
    rejects<std::invalid_argument>([&] { r.call(saved, {a}); });
    rejects<std::logic_error>([&] { (void)(-a); });
    rejects<std::logic_error>([&] { (void)(3.0+a); });
    rejects<std::logic_error>([&] { (void)(a*a); });
    rejects<std::logic_error>([&] { (void)af::fma(2.0, 3.0, square); });
    rejects<std::logic_error>([&] { (void)af::select(test, 1, 2); });
    rejects<std::logic_error>([&] { (void)curve()(a); });
    rejects<std::logic_error>([&] { (void)quadratic()(1, a); });
    check(r.nodeCount() == 1, "Closed handle polluted next recording");
    const auto fresh = r.finalizeAndReset(r.call(f, {x+1})[0]);
    unsigned index = 0;
    for (const auto& model : {f, saved, fresh}) {
        auto w = model.createWorkspace();
        w.setInputs({3});
        model.forward(w);
        model.reverse(w);
        const double input = index++ == 2 ? 4 : 3;
        check(w.value() == input*input && w.gradient(0) == 2*input, "Snapshot mismatch");
    }
    const auto literal = r.finalizeAndReset(-0.0);
    auto w = literal.createWorkspace();
    w.setInputs({});
    literal.forward(w);
    check(std::signbit(w.value()) && !literal.inputCount(), "Empty recording literal");
}

// Cross both storage paths with prefix outputs, trailing and interleaved
// inputs, dead bodies, optional custom rules and repeated results.
void equivalence(unsigned seed) {
    std::minstd_rand gen(103 + seed);
    af::Recorder r;
    if (seed % 3 == 1) r.reserveNodes(512);
    if (seed % 3 == 2) r.reserveNodes(4096);
    af::CustomRegistry registry;
    const auto cost = quadratic();
    const auto adjust = curve();
    registry.bind(1, cost);
    registry.bind(2, adjust);
    Vars args{r.input()};
    if (seed % 2) args.push_back(r.input());
    const auto pick = [&] { return args[gen()%args.size()]; };
    auto p = args[0];
    for (Index i = 0; i < 80; ++i) {
        const auto x = pick();
        if (seed % 4 == 2 && i%10 == 0) args.push_back(r.input());
        if (seed % 5 == 0) (void)af::sqrt(x-x-1.0); // unreachable
        switch (gen()%7) {
        case 0: p = af::sin(p); break;
        case 1: p = af::fma(x, p, x); break;
        case 2: p = af::select(x < p, p, x); break;
        case 3: p = p - x; break;
        case 4: p = adjust(p); break;
        case 5: p = cost(p,x); break;
        default: p = p + x; break;
        }
        // Keep the chain bounded for the chosen inputs.
        p = af::tanh(p * 0.125);
        args.push_back(p);
    }
    if (seed % 4 == 3) (void)r.input();
    Vars outputs{p, -0.0, args[0], pick(), p};
    if (seed % 13 == 0) outputs = {args[0], -2.0};
    if (seed % 17 == 0) outputs = {1.0, -0.0};
    const auto snapshot = r.finalize(outputs);
    const auto f = r.finalizeAndReset(outputs);
    check(registry.serialize(snapshot) == registry.serialize(f), "Changed archive");
    check(registry.serialize(af::optimize(snapshot)) == registry.serialize(af::optimize(f)),
          "Changed optimized archive");
    const Index n = f.inputCount();
    const Data point(n,0.5), direction(n,1.0);
    const af::CheckpointPlan plan(f, 9);
    auto w = plan.createHvpWorkspace();
    const af::SecondOrder ref(snapshot);
    auto old = ref.createWorkspace();
    Data g(n), h(n), a(n), b(n);
    for (Index k = 0; k < f.outputCount(); ++k) {
        const double x = plan.evaluateHvp(w, point, direction, g, h, k);
        const double y = ref.evaluate(old, point, direction, a, b, k);
        check(x == y && std::signbit(x) == std::signbit(y) && a == g && b == h,
              "Changed derivative after transfer");
    }
}

void captures() {
    af::Recorder r;
    auto x = r.input(), y = x;
    std::weak_ptr<double> used, unused;
    {
        const auto p = std::make_shared<double>(2), q = std::make_shared<double>(7);
        used = p; unused = q;
        y = af::CustomUnary([p](double a) { return *p*a; }, [p](double) { return *p; })(x);
        (void)af::CustomUnary([q](double a) { return *q*a; }, [q](double) { return *q; })(x);
    }
    {
        const auto f = r.finalizeAndReset(y);
        check(!used.expired() && unused.expired() && f.customFunctionCount() == 1, "Retained rules");
        auto w = f.createWorkspace();
        w.setInputs({4});
        f.forward(w);
        f.reverse(w);
        check(w.value() == 8 && w.gradient(0) == 2, "Transferred rule");
    }
    check(used.expired(), "Retired handle retained callback");
}
} // namespace

int main() {
    lifecycle();
    captures();
    for (unsigned seed = 0; seed < 100; ++seed) equivalence(seed);
}
