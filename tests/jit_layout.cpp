#include "native.hpp"
#include <adjointforge/acceleration.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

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
        d[p.nodes.size() * lanes + j] = 1.0;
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

// Cross signed displacement boundaries and reuse the same input and
// temporary ranges in successive native regions, including the tail.
void windowedSums(af::Backend target, Index lanes) {
    constexpr Index count = 1031;
    const Index rows = 2*lanes + 1;
    af::Recorder recorder;
    std::vector<af::Scalar> x;
    for (Index j = 0; j < count; ++j) x.push_back(recorder.input());
    af::Scalar total = 0.0;
    for (Index j = 0; j < count; ++j) {
        const auto square = x[j]*x[j];
        const auto term = j%2 ? -square : square;
        // The intermediate sum can have a different physical slot
        // from the square. A sign change also reads the sign mask.
        total = (total + term) + term;
        total = total + term;
    }
    const auto f = recorder.finalizeAndReset({total});
    const af::Accelerator plan(f, target, af::Compilation::jit);
    if (!plan.compiled()) throw std::runtime_error("Missing native accumulation");
    auto work = plan.createWorkspace();
    std::vector<double> inputs(rows*count), values(rows), gradient(inputs.size());
    for (Index pass = 0; pass < 2; ++pass) {
        for (Index k = 0; k < inputs.size(); ++k)
            inputs[k] = (static_cast<int>((k + pass*13)%2047) - 1023)/1024.0;
        plan.evaluate(work, inputs, rows, values, &gradient);
        for (Index i = 0; i < rows; ++i) {
            double expected = 0.0;
            for (Index j = 0; j < count; ++j) {
                const auto k = i*count + j;
                const double factor = j%2 ? -3.0 : 3.0;
                expected += factor*inputs[k]*inputs[k];
                if (gradient[k] != 2.0*factor*inputs[k])
                    throw std::runtime_error("Incorrect wide input derivative");
            }
            if (values[i] != expected) throw std::runtime_error("Incorrect wide sum");
        }
    }
}

bool verifyPullbacks(Index lanes) {
    // All four operations in log1p(sqrt(x)) + tan(y) share a reverse region.
    // Supply the primal values directly to isolate its packed calling convention.
    Graph g;
    g.inputs = 2;
    const auto x = g.append({Op::input, 0});
    const auto y = g.append({Op::input, 1});
    const auto root = g.append({Op::unary, x, 0, 0.0, Unary::sqrt});
    const auto log = g.append({Op::unary, root, 0, 0.0, Unary::log1p});
    const auto tangent = g.append({Op::unary, y, 0, 0.0, Unary::tan});
    const auto result = g.append({Op::add, log, tangent});
    const Program p(g, {result});
    const auto plan = compileNative(p, lanes);
    if (!plan) return false;
    if (plan->reverse.size() != 2 || plan->reverse.front().begin != p.inputs ||
        plan->reverse.front().end != p.nodes.size() || !plan->reverse.front().run)
        throw std::runtime_error("Expected one native sqrt/log1p/tan pullback region");

    const Index extra = p.nodes.size();
    const Index end = (extra + 1) * lanes;
    std::vector<double> values(end + 2), adjoints(end + 2);
    auto* v = values.data() + 1;
    auto* d = adjoints.data() + 1;
    values.front() = adjoints.front() = v[end] = d[end] = 123.0;
    for (Index j = 0; j < lanes; ++j) {
        v[x * lanes + j] = 0.5 + static_cast<double>(j);
        v[y * lanes + j] = 0.25 * static_cast<double>(j) - 0.75;
        v[root * lanes + j] = std::sqrt(v[x * lanes + j]);
        v[log * lanes + j] = std::log1p(v[root * lanes + j]);
        v[tangent * lanes + j] = std::tan(v[y * lanes + j]);
        v[result * lanes + j] = v[log * lanes + j] + v[tangent * lanes + j];
        v[extra * lanes + j] = -0.0;
        d[extra * lanes + j] = 1.0;
        d[x * lanes + j] = 0.75;
        d[y * lanes + j] = -0.25;
        d[result * lanes + j] = j == 1 ? 0.0 : (j % 2 ? 1.5 : -2.0);
    }
    const auto original = values;
    plan->reverse.front().run(v, d);
    for (Index j = 0; j < lanes; ++j) {
        const double seed = j == 1 ? 0.0 : (j % 2 ? 1.5 : -2.0);
        const double s = v[root * lanes + j], t = v[tangent * lanes + j];
        const double ds = seed / (1.0 + s);
        if (!(d[log * lanes + j] == seed && d[tangent * lanes + j] == seed &&
              std::abs(d[root * lanes + j] - ds) <= 1e-12 &&
              std::abs(d[x * lanes + j] - (0.75 + ds / (2.0 * s))) <= 1e-12 &&
              std::abs(d[y * lanes + j] - (-0.25 + seed * (1.0 + t * t))) <= 1e-12 &&
              d[extra * lanes + j] == 1.0 && std::signbit(v[extra * lanes + j])))
            throw std::runtime_error("Incorrect native sqrt/log1p/tan pullback");
    }
    if (values != original || adjoints.front() != 123.0 || d[end] != 123.0)
        throw std::runtime_error("Native pullback wrote outside adjoints");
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
        if (!verifyPullbacks(width)) return 77;
        windowedSums(target, width);
        ran = true;
        std::cout << af::backendName(target) << " unaligned layout passed\n";
    }
    return ran ? 0 : 77;
}
