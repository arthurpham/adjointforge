#include <adjointforge/adjointforge.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("Contract check failed");
}

template<class Error, class F>
void rejects(F action) {
    try { action(); } catch (const Error&) { return; }
    throw std::runtime_error("Expected exception");
}

void ownership() {
    af::Recorder r, other;
    auto x = r.input();
    auto foreign = other.input();
    rejects<std::invalid_argument>([&] { (void)(x * foreign); });
    rejects<std::invalid_argument>([&] { (void)r.finalize({x, foreign}); });
    rejects<std::invalid_argument>([&] { (void)r.finalize({}); });

    auto ignored = af::log(x); // Unreachable even when evaluated at negative x.
    (void)ignored;
    auto prod = x * x;
    auto y = r.input(); // Interleaved declaration.
    auto f = r.finalize(std::vector<af::Scalar>{prod, x, prod});
    require(f.nodeCount() == 3 && f.inputCount() == 2);
    auto w = f.createWorkspace();
    auto copy = f;
    auto z = r.input();
    auto g = r.finalize(z + y);
    require(g.inputCount() == 3 && f.inputCount() == 2);
    rejects<std::invalid_argument>([&] { g.forward(w); });
    rejects<std::logic_error>([&] { f.forward(w); });
    w.setInputs(std::vector<double>{-2.0, 3.0});
    copy.forward(w);
    require(w.value(0) == 4 && w.value(1) == -2 && w.value(2) == 4);
    f.reverse(w, std::vector<double>{2.0, 4.0, -0.5});
    require(w.gradient(0) == -2 && w.gradient(1) == 0);
    auto backup = w;
    auto& alias = w;
    w = std::move(alias);
    require(w.value() == 4 && w.gradient(0) == -2);
    w = g.createWorkspace();
    w = backup;
    require(w.value() == 4 && w.gradient(0) == -2);
    rejects<std::out_of_range>([&] { (void)w.value(3); });
    rejects<std::out_of_range>([&] { (void)w.gradient(2); });
    rejects<std::invalid_argument>([&] { g.reverse(w); });

    // An escaped handle must never alias a later recording.
    auto escaped = [] { af::Recorder tmp; return tmp.input(); }();
    rejects<std::invalid_argument>([&] { (void)r.finalize(escaped + 1.0); });
}

void constantsAndOperators() {
    af::Recorder r;
    auto fixed = r.finalize(af::sqrt(r.constant(0.0)));
    auto w = fixed.createWorkspace();
    w.setInputs(nullptr, 0);
    fixed.forward(w);
    fixed.reverse(w);
    require(w.value() == 0 && fixed.inputCount() == 0);

    auto x = r.input();
    auto expr = +x;
    expr += 3.0;
    expr *= 4.0;
    expr -= 8.0;
    expr /= 2.0;
    expr += x;
    expr -= x;
    expr *= x;
    expr /= x;
    const auto out = r.evaluate(5.0 - expr + 8.0 / x + 3.0 * x + 1.0, {2.0});
    require(out.value == 10.0 && out.gradient[0] == -1.0);
    require(r.evaluate((x - x) * 1e20 + x, {2.0}).gradient[0] == 1.0);
    require(r.evaluate(x / x, {1e-310}).gradient[0] == 0.0);
}

void errors() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    af::Recorder r;
    rejects<std::domain_error>([&] { (void)r.constant(inf); });
    auto x = r.input();
    auto y = r.input();
    auto f = r.finalize(x / y);
    auto w = f.createWorkspace();
    const double inputs[] = {2, 4};
    w.setInputs(inputs, 2);
    f.forward(w);
    f.reverse(w);
    require(w.value() == 0.5 && w.gradient(1) == -0.125);
    rejects<std::invalid_argument>([&] { f.reverse(w, nullptr, 1); });
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
    rejects<std::invalid_argument>([&] { f.reverse(w, {1.0, 2.0}); });
    rejects<std::out_of_range>([&] { f.reverse(w, 1); });
    rejects<std::domain_error>([&] { f.reverse(w, {nan}); });
    f.reverse(w, {2.0});
    require(w.gradient(0) == 0.5);
    f.forward(w);
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
    rejects<std::invalid_argument>([&] { w.setInputs(nullptr, 2); });
    rejects<std::domain_error>([&] { w.setInputs({1.0, inf}); });
    rejects<std::logic_error>([&] { f.forward(w); });
    w.setInputs({2, -0.0});
    rejects<std::domain_error>([&] { f.forward(w); });
    w.setInputs({1e300, 1e-300});
    rejects<std::overflow_error>([&] { f.forward(w); });
    w.setInputs({1, 1e-200});
    f.forward(w);
    rejects<std::overflow_error>([&] { f.reverse(w); });
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
    f.reverse(w, {0.0});
    require(w.gradient(0) == 0.0 && w.gradient(1) == 0.0);
}
} // namespace

int main() {
    ownership();
    constantsAndOperators();
    errors();
}
