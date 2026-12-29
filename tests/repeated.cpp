#include "../examples/repeated.hpp"
#include "custom_model.hpp"

namespace {
using namespace custom_test;

// A nonlinear state transition with mixed input/state partials. The final
// custom function supplies curvature in both arguments.
af::Function model(Index steps, bool expanded, bool finish) {
    af::Recorder r;
    const auto x = r.input(), rate = r.input();
    auto s = expanded ? x : r.input();
    for (Index i = 0; i < steps; ++i) s = 0.125*s*s + rate*s + 0.25*x;
    if (finish) s = quadratic()(s, x);
    return r.finalize(s);
}

void near(double actual, double expected) {
    check(std::abs(actual-expected) <= 1e-11*(1+std::abs(expected)), "Recurrence mismatch");
}

void compare(af::Backend backend, af::Compilation mode) {
    constexpr Index chunk = 7, rows = 17;
    const af::HvpAccelerator block(model(chunk, false, false), backend, mode);
    auto work = block.createWorkspace();
#ifdef AF_EXPECT_JIT
    if (backend != af::Backend::scalar && mode == af::Compilation::jit)
        check(block.compiledHvp(), "Missing compiled recurrence");
#endif
    repeated::Batch state(rows, 2);
    check(state.bufferBytes() == 17*rows*sizeof(double), "Batch accounting");
    Data x, v;
    for (Index i = 0; i < rows; ++i) {
        const double t = static_cast<double>(i)/16;
        x.insert(x.end(), {0.5+t, -0.125+0.25*t});
        v.insert(v.end(), {t-0.5, 0.125-t*t});
    }
    for (Index steps : {0, 1, 6, 7, 8, 29}) {
        const af::HvpAccelerator tail(model(steps%chunk, false, true), backend, mode);
        auto last = tail.createWorkspace();
        state.reset(x, v);
        for (Index i = 0; i < steps/chunk; ++i) state.advance(block, work);
        state.advance(tail, last);

        const af::SecondOrder all(model(steps, true, true));
        auto w = all.createWorkspace();
        Data gradient(2), product(2);
        for (Index i = 0; i < rows; ++i) {
            const Index j = 2*i;
            const double value = all.evaluate(w, {x[j], x[j+1]}, {v[j], v[j+1]}, gradient, product);
            near(state.values()[i], value);
            for (Index k = 0; k < 2; ++k) {
                near(state.gradients()[j+k], gradient[k]);
                near(state.products()[j+k], product[k]);
            }
        }
    }
}

void errors() {
    rejects<std::invalid_argument>([] { repeated::Batch empty(0, 1); });
    rejects<std::invalid_argument>([] { repeated::Batch empty(1, 0); });
    rejects<std::length_error>([] { repeated::Batch huge(1, (std::numeric_limits<Index>::max)()); });
    rejects<std::length_error>([] { repeated::Batch huge(Data().max_size()/2+1, 1); });
    repeated::Batch batch(1, 1);
    rejects<std::logic_error>([&] { (void)batch.products(); });
    rejects<std::invalid_argument>([&] { batch.reset({1}, {}); });
    rejects<std::domain_error>([&] { batch.reset({1}, {std::numeric_limits<double>::infinity()}); });

    af::Recorder r;
    const auto x = r.input(), s = r.input();
    const auto large = (std::numeric_limits<double>::max)();
    const af::HvpAccelerator overflow(r.finalize(large*x + large*s));
    auto scratch = overflow.createWorkspace();
    batch.reset({0}, {0});
    // Both local partials are finite. Their combination overflows.
    rejects<std::overflow_error>([&] { batch.advance(overflow, scratch); });
    rejects<std::logic_error>([&] { (void)batch.values(); });
    rejects<std::logic_error>([&] { batch.advance(overflow, scratch); });

    const af::HvpAccelerator root(r.finalize(af::log(s)+x));
    auto w = root.createWorkspace();
    batch.reset({-1}, {2});
    rejects<std::domain_error>([&] { batch.advance(root, w); });
    rejects<std::logic_error>([&] { (void)batch.gradients(); });
    batch.reset({1}, {2});
    batch.advance(root, w);
    near(batch.values()[0], 1);
    near(batch.gradients()[0], 2);
    near(batch.products()[0], -2);
}
} // namespace

int main() {
    errors();
    for (auto backend : {af::Backend::scalar, af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(backend)) continue;
        compare(backend, af::Compilation::interpret);
        compare(backend, af::Compilation::jit);
    }
}
