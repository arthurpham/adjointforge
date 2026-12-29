// Some host libraries include the Windows SDK before numerical headers.
// Exercise this ordering without requiring project-wide NOMINMAX.
#include <windows.h>
#include <adjointforge/parallel.hpp>
#include <adjointforge/reduction.hpp>
#include <adjointforge/hvp.hpp>
#include <adjointforge/jvp.hpp>
#include <adjointforge/serialization.hpp>
#include <adjointforge/registry.hpp>
#include <adjointforge/second_order.hpp>
#include <adjointforge/compact.hpp>
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/sparse.hpp>
#include <adjointforge/cache.hpp>
#include <adjointforge/tuning.hpp>
#include <adjointforge/optimize.hpp>
#include <algorithm>

template<class T>
T clamp_positive(T x, T upper) {
    using std::min;
    using std::max;
    using adjointforge::min;
    using adjointforge::max;
    return (min)((max)(T{}, x), upper);
}

int main() {
    adjointforge::Recorder r;
    auto x = r.input();
    auto cap = r.input();
    const auto f = adjointforge::optimize(r.finalize(clamp_positive(x, cap)));
    auto w = f.createWorkspace();
    std::vector<double> inputs{-1, 2, 1, 2, 3, 2}, values(3), gradients(6);
    adjointforge::evaluateBatch(f, w, inputs, 3, values, &gradients);
    for (unsigned i = 0; i < 3; ++i)
        if (values[i] != clamp_positive(inputs[i * 2], inputs[i * 2 + 1])) return 1;
    return gradients == std::vector<double>{0, 0, 1, 0, 0, 1} ? 0 : 1;
}
