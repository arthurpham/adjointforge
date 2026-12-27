#include <adjointforge/adjointforge.hpp>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace af = adjointforge;

namespace {
static_assert(!std::is_constructible_v<bool, af::Predicate>);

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
    throw std::runtime_error("Expected selection error");
}

template<class Compare>
void comparison(Compare cmp) {
    af::Recorder recorder;
    const auto x = recorder.input();
    const auto y = recorder.input();
    static_assert(std::is_same_v<decltype(cmp(x, y)), af::Predicate>);
    const auto f = recorder.finalize({
        af::select(cmp(x, y), 1.0, 0.0),
        af::select(cmp(x, 0.0), x, -1.0),
        af::select(cmp(0.0, x), 1.0, y)
    });
    auto w = f.createWorkspace();
    for (double a : {-2.0, -0.0, 0.0, 2.0}) {
        w.setInputs({a, 0.0});
        f.forward(w);
        const bool left = cmp(a, 0.0);
        const bool right = cmp(0.0, a);
        check(w.value(0) == (left ? 1.0 : 0.0), "Scalar comparison");
        check(w.value(1) == (left ? a : -1.0), "Right literal");
        check(w.value(2) == (right ? 1.0 : 0.0), "Left literal");
        f.reverse(w, 0);
        check(w.gradient(0) == 0.0 && w.gradient(1) == 0.0, "Predicate derivative");
        f.reverse(w, {0.0, 2.0, 3.0});
        check(w.gradient(0) == (left ? 2.0 : 0.0), "True arm derivative");
        check(w.gradient(1) == (right ? 0.0 : 3.0), "False arm derivative");
    }
}

template<class T>
T payoff(T spot, T strike) {
    return af::select(spot > strike, spot - strike, 0.0);
}

af::Function record() {
    af::Recorder recorder;
    auto x = recorder.input();
    auto y = recorder.input();
    return recorder.finalize({payoff(x, y), af::select(x >= y, x, y)});
}

void replay() {
    const auto f = record();
    auto w = f.createWorkspace();
    constexpr double k = 100.0;
    constexpr double h = 1e-4;
    for (double s : {95.0, 105.0, 100.0, 98.0}) {
        w.setInputs({s, k});
        f.forward(w);
        check(w.value() == payoff(s, k), "Double and recorded payoffs differ");
        f.reverse(w);
        if (s == k) {
            check(w.gradient(0) == 0.0 && w.gradient(1) == 0.0, "Strict tie");
        } else {
            const double ds = (payoff(s + h, k) - payoff(s - h, k)) / (2 * h);
            const double dk = (payoff(s, k + h) - payoff(s, k - h)) / (2 * h);
            check(std::abs(w.gradient(0) - ds) < 1e-8, "Spot sensitivity");
            check(std::abs(w.gradient(1) - dk) < 1e-8, "Strike sensitivity");
        }
        f.reverse(w, 1);
        check(w.value(1) == (s >= k ? s : k), "Selected scalar");
        check(w.gradient(0) == (s >= k ? 1.0 : 0.0), "First scalar derivative");
        check(w.gradient(1) == (s >= k ? 0.0 : 1.0), "Second scalar derivative");
    }
}

void domains_and_ownership() {
    af::Recorder recorder, other;
    auto x = recorder.input();
    auto y = other.input();
    rejects<std::invalid_argument>([&] { (void)af::select(true, x, y); });
    check(recorder.evaluate(af::select(false, 0.0, x), {3.0}).value == 3.0, "Fixed condition");
    auto positive = x > 0.0;
    rejects<std::invalid_argument>([&] { (void)(x > y); });
    rejects<std::invalid_argument>([&] { (void)af::select(positive, y, x); });
    rejects<std::invalid_argument>([&] { (void)af::select(positive, 0.0, y); });
    rejects<std::invalid_argument>([&] { (void)af::select(y < 0.0, x, x); });

    auto root = af::sqrt(x);
    auto chosen = af::select(positive, root, 0.0);
    auto zero = recorder.evaluate(chosen, {0.0});
    check(zero.value == 0.0 && zero.gradient.at(0) == 0.0, "Inactive singular derivative");
    auto predicate_only = recorder.evaluate(af::select(root > 0.0, 1.0, x), {0.0});
    check(predicate_only.gradient.at(0) == 1.0, "Condition differentiated");
    rejects<std::domain_error>([&] { recorder.evaluate(chosen, {-1.0}); });
    auto other_side = af::select(positive, x, af::sqrt(-x));
    rejects<std::domain_error>([&] { recorder.evaluate(other_side, {1.0}); });

    auto safe = af::select(positive, x, 1.0);
    auto guarded = af::select(positive, af::sqrt(safe), 0.0);
    auto negative = recorder.evaluate(guarded, {-1.0});
    check(negative.value == 0.0 && negative.gradient.at(0) == 0.0, "Guarded negative input");
    auto active = recorder.evaluate(guarded, {4.0});
    check(active.value == 2.0 && active.gradient.at(0) == 0.25, "Guarded positive input");
}
} // namespace

int main() {
    comparison([](auto a, auto b) { return a > b; });
    comparison([](auto a, auto b) { return a >= b; });
    comparison([](auto a, auto b) { return a < b; });
    comparison([](auto a, auto b) { return a <= b; });
    comparison([](auto a, auto b) { return a == b; });
    comparison([](auto a, auto b) { return a != b; });
    replay();
    domains_and_ownership();
}
