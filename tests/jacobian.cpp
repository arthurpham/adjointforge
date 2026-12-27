#include <adjointforge/adjointforge.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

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
    throw std::runtime_error("Expected Jacobian error");
}

void layout_and_weights() {
    af::Recorder r;
    const auto x = r.input();
    const auto y = r.input();
    (void)r.input(); // The unused input still owns a column.
    const auto xy = x * y;
    const auto f = r.finalize({xy, r.constant(1.0), y, xy, x * x - 2.0 * y});
    auto w = f.createWorkspace();
    std::vector<double> matrix(f.outputCount() * f.inputCount(), 99.0);
    auto* const storage = matrix.data();
    const std::vector<double> weights{0.5, 1.0, -3.0, 0.25, 2.0};
    for (double a : {3.0, -2.0}) {
        w.setInputs({a, 5.0, 7.0});
        f.forward(w);
        f.jacobian(w, matrix);
        check(matrix.data() == storage, "Jacobian replaced caller storage");
        check(matrix == std::vector<double>{5, a, 0,  0, 0, 0,  0, 1, 0,
                                             5, a, 0,  2*a, -2, 0}, "Jacobian layout");
        check(w.gradient(0) == 2*a && w.gradient(1) == -2 && w.gradient(2) == 0,
              "Final row missing from workspace");
        f.reverse(w, weights);
        for (std::size_t j = 0; j < f.inputCount(); ++j) {
            double expected = 0;
            for (std::size_t i = 0; i < weights.size(); ++i)
                expected += weights[i] * matrix[i * f.inputCount() + j];
            check(w.gradient(j) == expected, "Weighted reverse disagrees with matrix");
        }
    }
}

void preconditions() {
    af::Recorder r;
    auto x = r.input();
    const auto f = r.finalize({x, x*x});
    auto w = f.createWorkspace();
    const std::vector<double> sentinel{7.0, 9.0};
    auto matrix = sentinel;
    w.setInputs({2.0});
    rejects<std::logic_error>([&] { f.jacobian(w, matrix); });
    check(matrix == sentinel, "Missing forward changed destination");
    f.forward(w);
    auto other = r.finalize({x, x + 1.0});
    rejects<std::invalid_argument>([&] { other.jacobian(w, matrix); });
    check(matrix == sentinel, "Incompatible workspace changed destination");
    for (std::size_t size : {0u, 1u, 3u}) {
        std::vector<double> wrong(size, 17.0);
        const auto before = wrong;
        rejects<std::invalid_argument>([&] { f.jacobian(w, wrong); });
        check(wrong == before, "Buffer size error changed destination");
    }
    f.jacobian(w, matrix);
    check(matrix == std::vector<double>{1, 4}, "Failed to recover after validation");
}

void reverse_failure() {
    af::Recorder r;
    const auto x = r.input();
    const auto y = r.input();
    const auto f = r.finalize({x + y, af::sqrt(x), y * y});
    auto w = f.createWorkspace();
    std::vector<double> matrix(6, 9.0);
    w.setInputs({0.0, 3.0});
    f.forward(w);
    rejects<std::domain_error>([&] { f.jacobian(w, matrix); });
    check(matrix.size() == 6, "Failure resized matrix");
    for (double d : matrix) check(std::isnan(d), "Partial Jacobian escaped");
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
    w.setInputs({4.0, 3.0});
    f.forward(w);
    f.jacobian(w, matrix);
    check(matrix == std::vector<double>{1, 1, 0.25, 0, 0, 6}, "Recovery after singularity");
}

void zero_columns() {
    af::Recorder r;
    const auto f = r.finalize({r.constant(2.0), r.constant(5.0)});
    auto w = f.createWorkspace();
    std::vector<double> empty;
    w.setInputs({});
    f.forward(w);
    f.jacobian(w, empty);
    check(empty.empty() && w.value(1) == 5.0, "Zero-column Jacobian");
}
} // namespace

int main() {
    layout_and_weights();
    preconditions();
    reverse_failure();
    zero_columns();
}
