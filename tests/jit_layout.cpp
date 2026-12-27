#include "native.hpp"
#include <adjointforge/acceleration.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
namespace af = adjointforge;
using namespace af::detail;

bool verify(Index lanes, Index inputs) {
    // x * exp(-(x - y)) has two native forward regions surrounding exp,
    // but just one reverse region for ordinary inputs.
    Graph g;
    g.inputs = inputs;
    for (Index i = 0; i < inputs; ++i) g.append({Op::input, i});
    const auto last = inputs - 1;
    const auto diff = g.append({Op::sub, 0, last});
    const auto neg = g.append({Op::unary, diff, 0, 0.0, Unary::neg});
    const auto ex = g.append({Op::unary, neg, 0, 0.0, Unary::exp});
    const auto result = g.append({Op::mul, 0, ex});
    const Program p(g, {result});
    const auto plan = compileNative(p, lanes);
    if (!plan) return false;
    // The final entry in each list is a sentinel.
    if (plan->forward.size() != 3 || plan->reverse.size() != 2 ||
        plan->forward.front().end != ex || plan->forward[1].begin != result ||
        plan->reverse.front().begin != inputs || plan->reverse.front().end != result + 1)
        throw std::runtime_error("Unexpected native exponential regions");

    // Exercise unaligned vector accesses including compressed displacements.
    alignas(64) double values[1200]{}, adjoints[1200]{};
    double* v = values + 1;
    double* d = adjoints + 1;
    const Index end = (p.nodes.size() + 1) * lanes;
    if (end + 1 >= 1200) throw std::logic_error("Invalid layout test dimensions");
    values[0] = adjoints[0] = v[end] = d[end] = 123.0;
    for (Index j = 0; j < lanes; ++j) {
        v[j] = static_cast<double>(j) + 1.0;
        v[last * lanes + j] = 3.0;
        v[p.nodes.size() * lanes + j] = -0.0;
        d[result * lanes + j] = 1.0;
    }
    plan->forward[0].run(v, nullptr);
    for (Index j = 0; j < lanes; ++j)
        v[ex * lanes + j] = std::exp(v[neg * lanes + j]);
    plan->forward[1].run(v, nullptr);
    plan->reverse[0].run(v, d);
    for (Index j = 0; j < lanes; ++j) {
        const double e = std::exp(3.0 - v[j]);
        const double product = v[j] * e;
        if (!(std::abs(v[result * lanes + j] - product) <= 1e-12 &&
              std::abs(d[j] - (e - product)) <= 1e-12 &&
              std::abs(d[last * lanes + j] - product) <= 1e-12))
            throw std::runtime_error("Incorrect native exponential pullback");
    }
    if (values[0] != 123.0 || adjoints[0] != 123.0 || v[end] != 123.0 || d[end] != 123.0)
        throw std::runtime_error("Write outside packed workspace");
    return true;
}
} // namespace

int main() {
    bool ran = false;
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        const Index width = target == af::Backend::sse2 ? 2 : target == af::Backend::avx2 ? 4 : 8;
        for (Index inputs : {2, 3, 4, 7, 8, 124, 127, 128, 129})
            if (!verify(width, inputs)) return 77;
        ran = true;
        std::cout << af::backendName(target) << " unaligned layout passed\n";
    }
    return ran ? 0 : 77;
}
