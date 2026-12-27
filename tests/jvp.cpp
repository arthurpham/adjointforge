#include <adjointforge/adjointforge.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace af = adjointforge;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected) {
    check(std::abs(actual - expected) <= 1e-12 * (1.0 + std::abs(expected)), "JVP mismatch");
}

template<class Error, class Action>
void rejects(Action action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Expected JVP error");
}

void directional_derivatives() {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto fused = af::fma(x, y, x);
    auto f = r.finalize({af::pow(x, y), af::atan2(x, y), af::hypot(x, y), fused,
                         af::exp(af::log(x)) - x / y, fused, r.constant(7.0), y});
    auto w = f.createWorkspace();
    w.setInputs({3.0, 4.0});
    f.forward(w);
    f.reverse(w, 3);
    const std::vector<double> direction{2.0, -1.0};
    std::vector<double> result(f.outputCount(), 99.0);
    auto* const storage = result.data();
    f.jvp(w, direction, result);
    check(result.data() == storage && result.size() == 8, "Result storage changed");
    check(w.value(3) == 15.0, "Forward values lost");
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
    const std::vector<double> expected{81 * (8.0 / 3 - std::log(3.0)), 11.0 / 25,
                                       2.0 / 5, 7, 2 - 11.0 / 16, 7, 0, -1};
    for (std::size_t i = 0; i < result.size(); ++i) near(result[i], expected[i]);

    // weights^T (J direction) = (J^T weights)^T direction.
    const std::vector<double> weights{-1, 2, 0.5, 3, 4, -2, 0.125, -1};
    f.reverse(w, weights);
    double weighted = 0;
    for (std::size_t i = 0; i < result.size(); ++i) weighted += weights[i] * result[i];
    near(weighted, direction[0] * w.gradient(0) + direction[1] * w.gradient(1));
    f.jvp(w, {0.0, 0.0}, result);
    for (double d : result) check(d == 0.0, "Stale tangent");
}

void active_paths() {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto root = af::sqrt(x);
    auto f = r.finalize({af::select(x > 0.0, root, y), af::select(root > 0.0, x, y),
                         (af::min)(y, root), (af::max)(y, root), (af::min)(x, y)});
    auto w = f.createWorkspace();
    std::vector<double> result(f.outputCount());
    w.setInputs({0.0, 0.0});
    f.forward(w);
    // At a tie, both min and max select their first argument. The singular
    // square root is needed for comparisons but never as a tangent.
    f.jvp(w, {2.0, -1.0}, result);
    check(result == std::vector<double>{-1, -1, -1, -1, 2}, "Inactive root or tie");
    w.setInputs({4.0, 3.0});
    f.forward(w);
    f.jvp(w, {2.0, -1.0}, result);
    check(result == std::vector<double>{0.5, 2, 0.5, -1, -1}, "Changed active paths");
}

void errors_and_recovery() {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto f = r.finalize({y, af::sqrt(x)});
    auto w = f.createWorkspace();
    const std::vector<double> sentinel{7.0, 9.0};
    auto result = sentinel;
    w.setInputs({0.0, 2.0});
    rejects<std::logic_error>([&] { f.jvp(w, {0, 2}, result); });
    f.forward(w);
    rejects<std::invalid_argument>([&] { r.finalize({x, y}).jvp(w, {0, 2}, result); });
    rejects<std::invalid_argument>([&] { f.jvp(w, result, result); });
    rejects<std::invalid_argument>([&] { f.jvp(w, {0}, result); });
    std::vector<double> wrong(3, 5.0);
    rejects<std::invalid_argument>([&] { f.jvp(w, {0, 2}, wrong); });
    check(wrong == std::vector<double>(3, 5.0), "Shape failure changed result");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    rejects<std::domain_error>([&] { f.jvp(w, {0, nan}, result); });
    rejects<std::domain_error>([&] { f.jvp(w, {1, 2}, result); });
    check(result == sentinel, "JVP failure changed result");
    f.jvp(w, {0, 2}, result);
    check(result == std::vector<double>{2, 0}, "Zero tangent at singularity");
}

void cancellations() {
    af::Recorder r;
    auto x = r.input();
    auto y = r.input();
    auto f = r.finalize({af::fma(x, y, x), af::fma(y, x, x)});
    auto w = f.createWorkspace();
    std::vector<double> result(2);
    w.setInputs({1.0, -1.0});
    f.forward(w);
    f.jvp(w, {1e300, 1.0}, result);
    check(result[0] == 1 && result[1] == 1, "Repeated operand cancellation");
}

void no_inputs() {
    af::Recorder r;
    auto f = r.finalize(r.constant(42.0));
    auto w = f.createWorkspace();
    w.setInputs({});
    f.forward(w);
    std::vector<double> result{1.0};
    f.jvp(w, {}, result);
    check(result[0] == 0.0, "Constant derivative");
}
} // namespace

int main() {
    directional_derivatives();
    active_paths();
    errors_and_recovery();
    cancellations();
    no_inputs();
}
