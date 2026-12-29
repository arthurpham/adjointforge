#include "jit_memory.hpp"
#include "native.hpp"
#include <adjointforge/hvp.hpp>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using namespace af::detail;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

Program fragmented() {
    Graph graph;
    graph.inputs = 2;
    const auto x = graph.append({Op::input, 0});
    auto y = graph.append({Op::input, 1});
    for (unsigned i = 0; i < 2048; ++i) {
        y = graph.append({Op::mul, x, y});
        y = graph.append({Op::unary, y, 0, 0.0, Unary::sqrt});
        y = graph.append({Op::unary, y, 0, 0.0, Unary::sin});
    }
    return Program(graph, {y});
}

bool verify(const Program& p, Index lanes, Sweeps sweep) {
    const auto a = compileNative(p, lanes, sweep);
    if (!a) return false;
    const auto b = compileNative(p, lanes, sweep);
    check(b && a->bytes == b->bytes && a->bytes > 65536 && a->bytes <= 16u*1024u*1024u,
          "Unexpected JIT size");
    check(std::equal(a->storage->data(), a->storage->data()+a->bytes, b->storage->data()),
          "Nondeterministic region contents or padding");
    check(a->roots.size() == 2048 && a->roots == b->roots, "Lost active square roots");
    for (Index i = 0; i < a->roots.size(); ++i)
        check(a->roots[i] == 3*i+3, "Wrong root order");
    for (const auto* spans : {&a->forward, &a->reverse, &a->tangent, &a->curvature}) {
        if (spans->empty()) continue;
        check(spans->size() == 2049 && !spans->back().run, "Lost a fragmented region");
        for (Index k = 0; k + 1 < spans->size(); ++k) {
            const auto& span = (*spans)[k];
            check(span.run && span.begin < span.end && span.end <= p.nodes.size() &&
                  span.offset >= 16 && span.offset < a->bytes && span.offset%16 == 0,
                  "Misaligned or invalid region");
        }
    }
    return true;
}

void power(Index exponent, bool native) {
    af::Recorder r;
    const auto x = r.input();
    auto y = x;
    for (Index i = 1; i < exponent; ++i) y *= x;
    const af::HvpAccelerator plan(r.finalize(y), af::Backend::sse2, af::Compilation::jit);
    check(plan.backend() == af::Backend::sse2 && plan.compiled() == native &&
          plan.compiledHvp() == native && (plan.codeBytes() != 0) == native,
          "Incorrect JIT budget fallback");
    auto w = plan.createWorkspace();
    std::vector<double> inputs(3, 1), d{-1, 0, 2}, prices(3), gradients(3), products(3);
    plan.evaluate(w, inputs, d, 3, prices, gradients, products);
    const auto n = static_cast<double>(exponent);
    for (Index k = 0; k < 3; ++k)
        check(prices[k] == 1 && gradients[k] == n && products[k] == n*(n-1)*d[k],
              "Incorrect HVP at a code buffer growth boundary");
}
} // namespace

int main() {
    if (!af::isAvailable(af::Backend::sse2)) return 77;
    const auto p = fragmented();
    for (Index lanes : {0, 1, 3, 7, 16})
        check(!compileNative(p, lanes), "Invalid vector width");
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        const Index width = target == af::Backend::sse2 ? 2 : target == af::Backend::avx2 ? 4 : 8;
        for (auto sweep : {Sweeps::firstOrder, Sweeps::jvp, Sweeps::hvp})
            if (!verify(p, width, sweep)) return 77;
    }
    // A dense chain of active multiplications outgrows the initial
    // estimate. A much larger one must fall back as a whole at 16 MiB.
    power(4097, true);
    power(180001, false);
    power(17, true);
}
