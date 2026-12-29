#include <adjointforge/adjointforge.hpp>
#include <adjointforge/custom.hpp>
#include <adjointforge/serialization.hpp>
#include <adjointforge/optimize.hpp>
#include <cmath>
#include <stdexcept>

namespace af = adjointforge;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class Action>
void rejects(Action action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Expected optimization error");
}

void repeated_expressions() {
    af::Recorder r;
    const auto three = r.constant(3.0);
    auto x = r.input();
    auto sum = af::sqrt(three * three) + x;
    auto y = r.input();
    (void)af::log(-three); // A dead constant expression must never run.
    (void)r.input();
    const auto f = r.finalize({sum * y, (three + x) * y, y * sum, x});
    const auto fast = af::optimize(f);
    check(fast.inputCount() == 3 && fast.outputCount() == 4, "Changed signature");
    // Three inputs, one folded constant, one sum and two ordered products.
    check(fast.nodeCount() == 7 && f.nodeCount() > 7, "Unexpected compact graph");
    check(af::optimize(fast).nodeCount() == fast.nodeCount(), "Second pass changed size");
    auto original = f.createWorkspace();
    original.setInputs({2.0, 4.0, 100.0});
    rejects<std::invalid_argument>([&] { fast.forward(original); });
    f.forward(original);
    check(original.value() == 20.0, "Original function changed");

    auto w = fast.createWorkspace();
    w.setInputs({2.0, 4.0, 100.0});
    fast.forward(w);
    check(w.value(0) == 20.0 && w.value(1) == 20.0 && w.value(2) == 20.0 &&
          w.value(3) == 2.0, "Output order or alias lost");
    fast.reverse(w, {1.5, -0.5, 2.0, -1.0});
    check(w.gradient(0) == 11.0 && w.gradient(1) == 15.0 && w.gradient(2) == 0.0,
          "Duplicate outputs or unused input lost");
}

void long_chain() {
    // All operations are distinct. Include a later input that has no users.
    af::Recorder r;
    auto x = r.input(), total = x;
    constexpr int steps = 65539;
    for (int i = 0; i < steps; ++i) total += x;
    auto unused = r.input();
    const auto f = r.finalize({total, -0.0, total, unused});
    const auto g = af::optimize(f);
    check(af::serialize(f) == af::serialize(g), "Distinct operations changed");
    auto w = g.createWorkspace();
    w.setInputs({2, -3});
    g.forward(w);
    g.reverse(w, {2, 0, -1, 0});
    check(w.value() == 2*(steps + 1) && w.gradient(0) == steps + 1 && w.gradient(1) == 0,
          "Deep optimization or remapping failure");
}

void separated_constants() {
    int calls = 0;
    const af::CustomUnary twice([&](double v) { ++calls; return 2*v; },
                                [](double) { return 2.; });
    af::Recorder r;
    auto x = r.input();
    const auto one = r.constant(1);
    const auto two = twice(one);
    auto result = two*x;
    // Keep an early computed literal across a long span of active nodes.
    for (int i = 0; i < 8192; ++i) result += x;
    auto sum = two;
    for (int i = 0; i < 1025; ++i) sum += one;
    const auto scale = af::fma(sum, two, -one);
    const auto repeated = af::select(one < two, scale, -one);
    const auto original = r.finalize({result, two*x, scale*x, repeated*x, 2053*x, -0.0});
    const auto g = af::optimize(original);
    check(calls == 1 && g.customFunctionCount() == 0, "A constant callback must fold only once");
    // Input, two constants, two products, the chain of adds and negative zero.
    check(g.nodeCount() == 8198, "Unexpected repeated or dead expression");
    const auto saved = af::serialize(g);
    check(saved == af::serialize(af::optimize(af::deserialize(saved))), "Unstable canonical graph");
    auto w = g.createWorkspace();
    w.setInputs({3});
    g.forward(w);
    g.reverse(w, {1, -1, 3, 5, -4, 0});
    check(w.value(0) == 8194*3 && w.value(1) == 6 && w.value(2) == 2053*3 &&
          w.value(2) == w.value(3) && w.value(3) == w.value(4) && std::signbit(w.value(5)) &&
          w.gradient(0) == 8192 + 4*2053, "Folded constants or repeated products");
    check(calls == 1, "Folded callback executed during replay");

    af::Recorder inputs;
    const auto first = inputs.input();
    (void)inputs.input();
    check(af::optimize(inputs.finalize({first, first})).nodeCount() == 2, "All-input graph");
}

void ordered_operands() {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto lt = x < y;
    auto f = af::optimize(r.finalize({
        (af::min)(x, y), (af::min)(y, x), (af::max)(x, y),
        af::select(lt, x, 1.0), af::select(lt, x, 2.0),
        af::select(x <= y, x, 1.0), af::fma(x, y, x), af::fma(x, y, y)
    }));
    auto w = f.createWorkspace();
    w.setInputs({3.0, 3.0});
    f.forward(w);
    f.reverse(w, {1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    check(w.gradient(0) == 1.0 && w.gradient(1) == 2.0, "Tie order changed");
    check(w.value(3) == 1.0 && w.value(4) == 2.0 && w.value(5) == 3.0,
          "Distinct comparisons or branches merged");
    w.setInputs({3.0, 4.0});
    f.forward(w);
    check(w.value(0) == 3.0 && w.value(2) == 4.0, "Distinct binary operations merged");
    check(w.value(6) == 15.0 && w.value(7) == 16.0, "Distinct addends merged");
}

void constants() {
    af::Recorder r;
    auto p = r.constant(0.0);
    auto n = r.constant(-0.0);
    auto f = af::optimize(r.finalize({p, n, -p, af::atan2(n, -1.0), af::atan2(p, -1.0)}));
    check(f.nodeCount() == 4, "Constant folding or signed zero identity");
    auto w = f.createWorkspace();
    w.setInputs({});
    f.forward(w);
    check(!std::signbit(w.value(0)) && std::signbit(w.value(1)) && std::signbit(w.value(2)),
          "Lost signed zero");
    check(w.value(3) < 0 && w.value(4) > 0, "Lost signed angle");
    const auto invalid = r.finalize(af::log(p));
    rejects<std::domain_error>([&] { (void)af::optimize(invalid); });
}
} // namespace

int main() {
    repeated_expressions();
    long_chain();
    separated_constants();
    ordered_operands();
    constants();
}
