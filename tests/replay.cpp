#include <adjointforge/adjointforge.hpp>
#include <array>
#include <cmath>
#include <future>
#include <stdexcept>

namespace af = adjointforge;

namespace {
template<class T>
T payment(T cash, T rate) {
    using std::exp;
    return cash * exp(-rate * 2.0);
}

af::Function record() {
    af::Recorder recorder;
    auto cash = recorder.input();
    auto rate = recorder.input();
    auto pv = payment(cash, rate);
    using std::log;
    return recorder.finalize({pv, log(pv)});
}

void near(double actual, double expected, double tolerance = 1e-12) {
    if (!(std::abs(actual - expected) <= tolerance * (1.0 + std::abs(expected))))
        throw std::runtime_error("Replay value or gradient mismatch");
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected replay error");
}

void check_recovery(const af::Function& f) {
    auto w = f.createWorkspace();
    rejects<std::logic_error>([&] { f.reverse(w); });
    rejects<std::invalid_argument>([&] { w.setInputs({1.0}); });
    w.setInputs({100.0, 0.05});
    f.forward(w);
    f.reverse(w);
    near(w.gradient(0), std::exp(-0.1));

    w.setInputs({-1.0, 0.0});
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
    rejects<std::domain_error>([&] { f.forward(w); });
    // The failed second output must not leave the first one accessible.
    rejects<std::logic_error>([&] { (void)w.value(); });
    rejects<std::logic_error>([&] { f.reverse(w); });

    w.setInputs({1.0, 0.0});
    f.forward(w);
    near(w.value(), 1.0);
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
    f.reverse(w);
    near(w.gradient(1), -2.0);
}

double weighted(double cash, double rate) {
    const double pv = payment(cash, rate);
    return 0.5 * pv - 3.0 * std::log(pv);
}

void scenarios(const af::Function& f, int worker) {
    auto w = f.createWorkspace();
    for (int i = 0; i < 250; ++i) {
        const double cash = 10.0 + i + 0.25 * worker;
        const double rate = (i - 50) * 0.001;
        const double pv = payment(cash, rate);
        w.setInputs({cash, rate});
        f.forward(w);
        near(w.value(0), pv);
        near(w.value(1), std::log(pv));

        // All reverse sweeps reuse the same forward values and start fresh.
        f.reverse(w, 1);
        near(w.gradient(0), 1.0 / cash);
        near(w.gradient(1), -2.0);
        f.reverse(w, {0.5, -3.0});
        constexpr double h = 1e-5;
        near(w.gradient(0), (weighted(cash + h, rate) - weighted(cash - h, rate)) / (2 * h), 1e-8);
        near(w.gradient(1), (weighted(cash, rate + h) - weighted(cash, rate - h)) / (2 * h), 1e-8);
        f.reverse(w);
        near(w.gradient(0), std::exp(-2.0 * rate));
        near(w.gradient(1), -2.0 * pv);
    }
}
} // namespace

int main() {
    const auto f = record(); // The recorder and all its handles have gone away.
    if (f.inputCount() != 2 || f.outputCount() != 2) return 1;
    check_recovery(f);
    std::array<std::future<void>, 4> workers;
    for (int i = 0; i < 4; ++i)
        workers[i] = std::async(std::launch::async, [&, i] { scenarios(f, i); });
    for (auto& worker : workers) worker.get();
}
