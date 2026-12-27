#include <adjointforge/batch.hpp>
#ifdef AF_TEST_ACCELERATION
#include <adjointforge/acceleration.hpp>
#endif
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
constexpr auto lean = af::WorkspaceMode::valuesOnly;

void check(bool result) {
    if (!result) throw std::runtime_error("Value-only workspace contract");
}

template<class Action>
void rejects(Action action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Value-only workspace allowed derivatives");
}

template<class Evaluate>
void batch(Evaluate evaluate) {
    // Includes whole blocks at each width, then a short scalar tail.
    Buffer inputs(19, 4.0), values(38, -1.0), gradients(19, -2.0);
    rejects([&] { evaluate(inputs, values, &gradients); });
    check(values == Buffer(38, -1.0) && gradients == Buffer(19, -2.0));
    for (auto bad : {9u, 18u}) {
        inputs[bad] = -1;
        bool threw = false;
        try { evaluate(inputs, values, nullptr); }
        catch (const std::domain_error&) { threw = true; }
        check(threw);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (i < bad) check(values[2 * i] == 2 && values[2 * i + 1] == 17);
            else check(std::isnan(values[2 * i]) && std::isnan(values[2 * i + 1]));
        }
        inputs[bad] = 4;
        evaluate(inputs, values, nullptr);
        check(values[2 * bad] == 2 && values.back() == 17);
    }
}
} // namespace

int main() {
    af::Recorder recorder;
    auto x = recorder.input();
    const auto f = recorder.finalize({sqrt(x), x * x + 1.0});
    check(f.workspaceBytes(lean) == f.nodeCount() * sizeof(double));
    check(f.workspaceBytes() == 2 * f.workspaceBytes(lean));
    auto w = f.createWorkspace(lean);
    check(!w.supportsDerivatives());
    w.setInputs({4.0});
    f.forward(w);
    Buffer matrix(2, 42.0);
    rejects([&] { f.reverse(w); });
    rejects([&] { f.reverse(w, {0.0, 1.0}); });
    rejects([&] { f.jvp(w, {1.0}, matrix); });
    rejects([&] { f.jacobian(w, matrix); });
    check(matrix == Buffer(2, 42.0) && w.value() == 2.0);
    auto copy = w;
    w = f.createWorkspace();
    check(w.supportsDerivatives() && !copy.supportsDerivatives());
    w = std::move(copy);
    check(!w.supportsDerivatives() && w.value(1) == 17);
    batch([&](const Buffer& in, Buffer& out, Buffer* grad) {
        af::evaluateBatch(f, w, in, in.size(), out, grad);
    });
#ifdef AF_TEST_ACCELERATION
    for (auto backend : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2,
                         af::Backend::avx512}) {
        for (auto mode : {af::Compilation::interpret, af::Compilation::jit}) {
            const af::Accelerator a(f, backend, mode);
            auto scratch = a.createWorkspace(lean);
            check(!scratch.supportsDerivatives() && a.createWorkspace().supportsDerivatives());
            const auto slots = a.width() == 1 ? 0 : (f.nodeCount() + (a.compiled() ? 1 : 0)) * a.width();
            check(a.workspaceBytes(lean) == f.workspaceBytes(lean) + slots * sizeof(double));
            check(a.workspaceBytes() == 2 * a.workspaceBytes(lean));
            batch([&](const Buffer& in, Buffer& out, Buffer* grad) {
                a.evaluate(scratch, in, in.size(), out, grad);
            });
        }
    }
#endif
}
