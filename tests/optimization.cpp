#include <adjointforge/adjointforge.hpp>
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
    ordered_operands();
    constants();
}
