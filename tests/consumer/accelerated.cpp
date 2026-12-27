#include <adjointforge/acceleration.hpp>
#include <vector>

int main() {
    adjointforge::Recorder recorder;
    auto x = recorder.input();
    const adjointforge::Accelerator a(recorder.finalize(x * x), adjointforge::Backend::automatic,
                                      adjointforge::Compilation::jit);
#ifdef EXPECT_JIT
    if (a.compiled() != static_cast<bool>(EXPECT_JIT)) return 2;
#endif
    auto scratch = a.createWorkspace();
    std::vector<double> inputs(17, 3.0), values(17), gradients(17);
    a.evaluate(scratch, inputs, 17, values, &gradients);
    for (std::size_t i = 0; i < inputs.size(); ++i)
        if (values[i] != 9.0 || gradients[i] != 6.0) return 1;
}
