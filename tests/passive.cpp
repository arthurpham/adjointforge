#include <adjointforge/adjointforge.hpp>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace af = adjointforge;

namespace {
static_assert(std::is_convertible_v<double, af::Scalar>);
static_assert(!std::is_constructible_v<double, af::Scalar>);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected scalar error");
}

template<class T>
T portfolio(T x) {
    const T units = 2.0;
    std::vector<T> terms(5);
    terms[1] = 5.0;
    terms[2] += (x - 1.0) * units;
    terms[3] = units - x;
    terms[4] = 2.0 * x / units;
    return std::accumulate(terms.begin(), terms.end(), T{});
}

void generic_model() {
    af::Recorder r;
    auto x = r.input();
    const auto model = portfolio(x);
    for (double input : {-3.0, 0.0, 4.0}) {
        const auto result = r.evaluate(model, {input});
        check(result.value == portfolio(input), "Generic accumulation");
        check(result.gradient.at(0) == 2.0, "Generic derivative");
    }
}

void passive_outputs() {
    af::Scalar zero;
    af::Scalar offset = 0.0;
    offset += 3.0;
    auto one = af::exp(zero);
    auto square = af::pow(offset, 2.0);
    auto fused = af::fma(offset, offset, one);
    auto selected = af::select(square < fused, fused, zero);
    af::Recorder r;
    const auto f = r.finalize({zero, one, square, fused, selected});
    auto w = f.createWorkspace();
    w.setInputs({});
    f.forward(w);
    check(w.value(0) == 0 && w.value(1) == 1 && w.value(2) == 9, "Passive arithmetic");
    check(w.value(3) == 10 && w.value(4) == 10, "Passive fused and select");

    auto x = r.input();
    const auto constant = r.evaluate(selected, {8.0});
    check(constant.gradient.at(0) == 0.0, "Constant output derivative");
    check(r.evaluate(af::pow(x, offset), {-2.0}).gradient.at(0) == 12.0, "Passive exponent");
}

void ownership() {
    af::Recorder a, b;
    auto x = a.input();
    auto y = b.input();
    af::Scalar p = x;
    p = 4.0; // Replacing an active handle must detach it from its recorder.
    check(a.evaluate(p * x, {3.0}).value == 12.0, "Left passive reuse");
    check(b.evaluate(y - p, {3.0}).value == -1.0, "Right passive reuse");
    check(b.evaluate(af::fma(p, p, y), {2.0}).value == 18.0, "Active third argument");
    check(a.evaluate(af::select(p > 0.0, x, p), {2.0}).gradient.at(0) == 1.0,
          "Passive predicate and active branch");
    auto bound = a.constant(4.0);
    rejects<std::invalid_argument>([&] { (void)(y + bound); });
    rejects<std::invalid_argument>([&] { (void)b.finalize(bound); });
    rejects<std::invalid_argument>([&] { (void)af::fma(p, x, y); });
    rejects<std::domain_error>([] { (void)af::Scalar(std::numeric_limits<double>::infinity()); });
    rejects<std::domain_error>([&] { p = std::numeric_limits<double>::quiet_NaN(); });
}
} // namespace

int main() {
    generic_model();
    passive_outputs();
    ownership();
}
