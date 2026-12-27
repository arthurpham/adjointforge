#include <adjointforge/adjointforge.hpp>
#include <stdexcept>
#include <type_traits>

namespace af = adjointforge;

static_assert(sizeof(af::detail::Node) <= 24, "Unexpected node growth");
static_assert(std::is_trivially_copyable_v<af::detail::Node>);

int main() {
    // Exercise the representational boundary without a huge allocation.
    using Slot = af::detail::Slot;
    Slot id = Slot::limit - 1;
    try {
        id = Slot::limit;
        return 1;
    } catch (const std::length_error&) {}
    if (id != Slot::limit - 1) return 1;

    // Cross the 16-bit boundary and process a deep graph without recursion.
    af::Recorder recorder;
    auto x = recorder.input();
    auto running = x;
    constexpr int steps = 100000;
    for (int i = 0; i < steps; ++i) running += x;
    auto y = recorder.input();
    auto f = recorder.finalize({running * y, x + y});
    if (f.nodeCount() != steps + 4) return 1;
    auto w = f.createWorkspace();
    w.setInputs({2, -3});
    f.forward(w);
    f.reverse(w);
    if (w.value() != -6 * (steps + 1) || w.value(1) != -1) return 1;
    if (w.gradient(0) != -3 * (steps + 1) || w.gradient(1) != 2 * (steps + 1)) return 1;
    f.reverse(w, 1);
    return w.gradient(0) == 1 && w.gradient(1) == 1 ? 0 : 1;
}
