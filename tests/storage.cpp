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

    af::Recorder sized;
    if (sized.nodeCount() != 0) return 1;
    const auto a = sized.input();
    auto b = a * 2;
    const auto before = sized.finalize(b);
    if (sized.nodeCount() != 3 || before.nodeCount() != 3) return 1;
    sized.reserveNodes(5000);
    const auto capacity = sized.nodeCapacity();
    sized.reserveNodes(2);
    if (capacity < 5000 || sized.nodeCapacity() != capacity) return 1;
    try {
        sized.reserveNodes(0x100000000ull);
        return 1;
    } catch (const std::length_error&) {}
    if (sized.nodeCount() != 3 || sized.nodeCapacity() != capacity) return 1;
    for (int i = 0; i < 2048; ++i) b += a;
    if (sized.nodeCapacity() != capacity || sized.nodeCount() != 2051) return 1;
    if (sized.evaluate(b, {1}).value != 2050 || sized.nodeCount() != 2051) return 1;
    auto old = before.createWorkspace();
    old.setInputs({1});
    before.forward(old);
    if (old.value() != 2 || sized.finalize({a, 0}).nodeCount() != 2 ||
        sized.nodeCount() != 2051) return 1;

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
