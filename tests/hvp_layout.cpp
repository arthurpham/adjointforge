#include "native.hpp"
#include "cpu.hpp"
#include <adjointforge/acceleration.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
namespace af = adjointforge;
using namespace af::detail;

// Check the generated regions directly. A scalar fallback in the public
// evaluator would hide an accidentally unsupported node in a mixed graph.
bool fusedLayout(Index lanes) {
    Graph g;
    g.inputs = 3;
    for (Index i = 0; i < g.inputs; ++i) g.append({Op::input, i});
    Node node{Op::fused, 0, 1};
    node.c = 2;
    const Index result = g.append(node);
    const Program p(g, {result});
    const auto plan = compileNative(p, lanes, Sweeps::hvp);
    if (!plan) return false;
    const bool full = lanes == 8 || (lanes == 4 && cpuFeatures().avx2Fma);
    if (plan->forward.size() != (full ? 2u : 1u) ||
        plan->tangent.size() != (full ? 2u : 1u) ||
        plan->reverse.size() != 2 || plan->curvature.size() != 2)
        throw std::runtime_error("Unexpected fused region selection");

    // Slots 0..3, a constant slot and four tangent slots, plus guards.
    alignas(64) double values[74]{}, adjoints[74]{};
    auto* v = values + 1;
    auto* a = adjoints + 1;
    auto* d = v + 5*lanes;
    auto* h = a + 5*lanes;
    values[0] = adjoints[0] = v[9*lanes] = a[9*lanes] = -9;
    for (Index j = 0; j < lanes; ++j) {
        v[j] = d[j] = 1.0 + 0x1p-27;
        v[lanes+j] = 1.0 - 0x1p-27;
        v[2*lanes+j] = d[2*lanes+j] = -1;
        a[3*lanes+j] = 2;
        h[3*lanes+j] = 1;
    }
    for (const auto* ranges : {&plan->forward, &plan->reverse, &plan->tangent, &plan->curvature}) {
        if (ranges->size() == 1) continue;
        const auto& span = ranges->front();
        if (span.begin != 3 || span.end != 4 || !span.run)
            throw std::runtime_error("Malformed fused region");
        span.run(v, a);
    }
    for (Index j = 0; j < lanes; ++j) {
        // Separate multiply and add rounds to zero. A fused instruction
        // retains the exact residual in the value and directional slots.
        if (full && (v[3*lanes+j] != -0x1p-54 || d[3*lanes+j] != -0x1p-54))
            throw std::runtime_error("Lost fused rounding");
        if (a[j] != 2*v[lanes+j] || a[lanes+j] != 2*v[j] || a[2*lanes+j] != 2 ||
            h[j] != v[lanes+j] || h[lanes+j] != 3*v[j] || h[2*lanes+j] != 1)
            throw std::runtime_error("Invalid fused adjoints or curvature");
    }
    if (values[0] != -9 || adjoints[0] != -9 || v[9*lanes] != -9 || a[9*lanes] != -9)
        throw std::runtime_error("Fused region wrote past the workspace");
    return true;
}

bool verify(Index lanes, Index inputs, bool chain) {
    Graph g;
    g.inputs = inputs;
    for (Index i = 0; i < inputs; ++i) g.append({Op::input, i});
    const Index last = inputs - 1;
    const auto product = g.append({Op::mul, 0, last});
    Index result = product;
    if (chain) {
        // z = -(x*y + x*y - x)/2 + (x*y - x*y). Reuse the same product
        // slot for every occurrence to exercise adjoint cache invalidation.
        const auto twice = g.append({Op::add, product, product});
        const auto diff = g.append({Op::sub, twice, 0});
        const auto neg = g.append({Op::unary, diff, 0, 0.0, Unary::neg});
        const auto two = g.append({Op::constant, 0, 0, 2.0});
        const auto half = g.append({Op::div, neg, two});
        const auto cancel = g.append({Op::sub, product, product});
        const auto z = g.append({Op::add, half, cancel});
        result = g.append({Op::mul, z, z});
    }
    const Program p(g, {result});
    const auto plan = compileNative(p, lanes, Sweeps::hvp);
    if (!plan) return false;

    const Index n = p.nodes.size(), base = n + 1, end = (2 * n + 1) * lanes;
    // Force unaligned SIMD addresses even if the allocator aligns its blocks.
    alignas(64) double values[2304]{}, adjoints[2304]{};
    if (end + 1 >= 2304) throw std::logic_error("Invalid HVP test dimensions");
    auto* v = values + 1;
    auto* a = adjoints + 1;
    auto* d = v + base * lanes;
    auto* h = a + base * lanes;
    values[0] = adjoints[0] = v[end] = a[end] = 123.0;
    for (Index j = 0; j < lanes; ++j) {
        const double lane = static_cast<double>(j);
        if (last) {
            v[last * lanes + j] = 0.25 * lane - 0.5;
            d[last * lanes + j] = 0.75 - 0.25 * lane;
        }
        v[j] = 1.25 - 0.5 * lane;
        d[j] = 0.25 * lane - 0.5;
        v[n * lanes + j] = -0.0;
        a[n * lanes + j] = 1.0;
        a[result * lanes + j] = 1.0;
        for (Index i = inputs; i < n; ++i)
            if (p.nodes[i].op == Op::constant) v[i * lanes + j] = p.nodes[i].literal;
    }
    for (const auto* sweep : {&plan->forward, &plan->reverse, &plan->tangent, &plan->curvature}) {
        if (sweep->size() < 2 || sweep->back().run)
            throw std::runtime_error("Missing native HVP region or sentinel");
        for (Index i = 0; i + 1 < sweep->size(); ++i) {
            const auto& span = (*sweep)[i];
            if (!span.run || span.begin >= span.end || span.end > n)
                throw std::runtime_error("Malformed native HVP region");
            span.run(v, a);
        }
        if (values[0] != 123.0 || adjoints[0] != 123.0 || v[end] != 123.0 || a[end] != 123.0)
            throw std::runtime_error("Native HVP guard overwritten");
    }

    // Dyadic operands keep every expected result exact, including the
    // intermediate adjoints and their directional derivatives.
    for (Index j = 0; j < lanes; ++j) {
        auto slot = [&](Index i, double value, double bar, double tangent, double curvature) {
            const auto k = i * lanes + j;
            if (v[k] != value || a[k] != bar || d[k] != tangent || h[k] != curvature) {
                std::cerr << lanes << " lanes, " << inputs << " inputs, node " << i
                          << ", lane " << j << '\n';
                throw std::runtime_error("Incorrect native HVP slot");
            }
        };
        if (v[n * lanes + j] != 0.0 || !std::signbit(v[n * lanes + j]) || a[n * lanes + j] != 1.0)
            throw std::runtime_error("Native HVP constant slot overwritten");
        const double lane = static_cast<double>(j);
        const double x = 1.25 - 0.5 * lane, dx = 0.25 * lane - 0.5;
        const double y = last ? 0.25 * lane - 0.5 : x;
        const double dy = last ? 0.75 - 0.25 * lane : dx;
        const double q = x * y, dq = dx * y + x * dy;
        for (Index i = 1; i < last; ++i) slot(i, 0, 0, 0, 0);
        if (!chain) {
            slot(product, q, 1, dq, 0);
            if (!last) slot(0, x, 2*x, dx, 2*dx);
            else {
                slot(0, x, y, dx, dy);
                slot(last, y, x, dy, dx);
            }
            continue;
        }
        const double b = 0.5 - y, z = x * b, dz = dx * b - x * dy;
        slot(0, x, 2*z*b, dx, 2*(dz*b - z*dy));
        slot(last, y, -2*z*x, dy, -2*(dz*x + z*dx));
        slot(product, q, -2*z, dq, -2*dz);
        slot(product + 1, 2*q, -z, 2*dq, -dz);
        slot(product + 2, -2*z, -z, -2*dz, -dz);
        slot(product + 3, 2*z, z, 2*dz, dz);
        slot(product + 4, 2, 0, 0, 0);
        slot(product + 5, z, 2*z, dz, 2*dz);
        slot(product + 6, 0, 2*z, 0, 2*dz);
        slot(product + 7, z, 2*z, dz, 2*dz);
        slot(result, z*z, 1, 2*z*dz, 0);
    }
    return true;
}
} // namespace

int main() {
    bool ran = false;
    for (auto target : {af::Backend::sse2, af::Backend::avx2, af::Backend::avx512}) {
        if (!af::isAvailable(target)) continue;
        const Index width = target == af::Backend::sse2 ? 2 : target == af::Backend::avx2 ? 4 : 8;
        if (!fusedLayout(width)) return 77;
        // Last short-displacement slots are 7, 3 and 127. Cross each
        // boundary with the low slots, the n+1 offset and the 2*n endpoint.
        for (Index inputs : {1, 2, 3, 4, 5, 6, 7, 8, 9, 61, 62, 63, 64, 124, 125, 126, 127, 128, 129}) {
            if (!verify(width, inputs, false)) return 77;
            if (inputs > 1 && !verify(width, inputs, true)) return 77;
        }
        ran = true;
    }
    return ran ? 0 : 77;
}
