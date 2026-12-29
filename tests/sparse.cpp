#include <adjointforge/sparse.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/serialization.hpp>
#include <algorithm>
#include <cmath>
#include <future>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Index = std::size_t;
using Buffer = std::vector<double>;
using Indices = std::vector<Index>;
using Invalid = std::invalid_argument;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected sparse Jacobian error");
}

void parity(const af::Function& f, const af::SparseJacobian& plan,
            af::SparseJacobianWorkspace& w, const Buffer& x) {
    const auto m = f.outputCount(), n = f.inputCount();
    auto dense = f.createWorkspace();
    Buffer matrix(m*n), values(m, -999), entries(plan.nonzeros(), -999);
    dense.setInputs(x);
    f.forward(dense);
    f.jacobian(dense, matrix);
    plan.evaluate(w, x, values, entries);

    for (Index limit : {Index(0), Index(1), Index(7), f.nodeCount()}) {
        auto checkpoint = af::CheckpointPlan(f, limit).createWorkspace();
        Buffer y(m), g(entries.size());
        plan.evaluate(checkpoint, x, y, g);
        check(values == y && entries == g, "Checkpointed CSR differs");
        for (Index i = 0; i < m; ++i)
            check(std::signbit(values[i]) == std::signbit(y[i]), "Checkpointed CSR sign");
    }

    const auto& offsets = plan.rowOffsets();
    const auto& columns = plan.columnIndices();
    check(offsets.size() == m+1 && offsets.front() == 0 && offsets.back() == entries.size() &&
          columns.size() == entries.size(), "Invalid CSR sizes");
    for (Index i = 0; i < m; ++i) {
        check(values[i] == dense.value(i) && std::signbit(values[i]) == std::signbit(dense.value(i)),
              "Incorrect sparse output");
        Index k = offsets[i];
        const Index end = offsets[i+1];
        check(k <= end && end <= columns.size(), "Invalid row bounds");
        for (Index j = 0; j < n; ++j) {
            const double actual = k != end && columns[k] == j ? entries[k++] : 0.0;
            check(actual == matrix[i*n+j], "Sparse and dense derivatives differ");
        }
        check(k == end, "Columns must be increasing and in range");
    }
}

void layout() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), gate = r.input(), a = r.input(), b = r.input();
    (void)r.input();
    const auto p = af::fma(y, x, y);
    const auto f = r.finalize({p, af::select(gate > 0.0, a, b), gate, -0.0, a, x, p,
                               af::select(gate < 0.0, 1.0, 2.0)});
    const af::SparseJacobian plan(f);
    check(plan.rowOffsets() == Indices{0,2,4,5,5,6,7,9,9} &&
          plan.columnIndices() == Indices{0,1,3,4,2,3,0,0,1}, "Unexpected branch pattern");
    check(plan.sweeps() == 3 && plan.nonzeros() == 9, "Greedy row grouping");
    auto run = [&](double offset) {
        const auto copy = plan;
        auto w = plan.createWorkspace();
        for (double z : {0.0, -2.0, 3.0})
            parity(f, copy, w, {z, offset, z, 2.0, offset-z, 123.0});
    };
    auto pending = std::async(std::launch::async, run, -4.0);
    run(0.0);
    pending.get();
}

void sparseGraphs() {
    std::minstd_rand rng(19421);
    for (unsigned trial = 0; trial < 12; ++trial) {
        af::Recorder r;
        std::vector<af::Scalar> x, outputs;
        for (Index j = 0; j < 31; ++j) x.push_back(r.input());
        for (unsigned i = 0; i < 53; ++i) {
            const auto a = x[rng()%x.size()], b = x[rng()%x.size()], c = x[rng()%x.size()];
            const auto u = 1.0+a*a;
            switch (i%5) {
            case 0: outputs.push_back(af::fma(a, b, c)); break;
            case 1: outputs.push_back(af::sin(b)/u); break;
            case 2: outputs.push_back(af::select(c > b, af::exp(a), b)); break;
            case 3: outputs.push_back((af::min)(a, (af::max)(b, c))); break;
            default: outputs.push_back(af::pow(u, b) + af::log1p(c*c)); break;
            }
        }
        const auto f = af::deserialize(af::serialize(af::optimize(r.finalize(outputs))));
        const af::SparseJacobian plan(f);
        auto w = plan.createWorkspace();
        Buffer point(x.size());
        for (unsigned pass = 0; pass < 4; ++pass) {
            for (double& value : point) value = (static_cast<double>(rng()%33)-16)/32;
            parity(f, plan, w, point);
        }
    }
}

void largeDiagonal() {
    // A dense matrix here exceeds 32 GiB. Keep a single sweep and linear storage.
    constexpr Index n = 65537;
    af::Recorder r;
    std::vector<af::Scalar> outputs;
    outputs.reserve(n);
    for (Index i = 0; i < n; ++i) {
        const auto x = r.input();
        outputs.push_back(x*x);
    }
    const auto f = r.finalize(outputs);
    const af::SparseJacobian plan(f);
    check(plan.nonzeros() == n && plan.sweeps() == 1, "Diagonal coloring");
    auto w = plan.createWorkspace();
    Buffer x(n), y(n), entries(n);
    for (Index i = 0; i < n; ++i) x[i] = static_cast<double>(i);
    plan.evaluate(w, x, y, entries);
    auto compact = af::CheckpointPlan(f).createWorkspace();
    Buffer v(n), g(n);
    plan.evaluate(compact, x, v, g);
    check(y == v && entries == g, "Wide checkpoint mismatch");
    for (Index i = 0; i < n; ++i)
        check(plan.rowOffsets()[i] == i && plan.columnIndices()[i] == i &&
              y[i] == x[i]*x[i] && entries[i] == 2*x[i], "Diagonal row mismatch");
}

void wraparound() {
    // Revisit exactly the same ancestors after the 16-bit marker wraps,
    // twice. All intervening rows name a single constant.
    af::Recorder r;
    const auto x = r.input(), p = x*x;
    // Force the general traversal, even with no control conflicts.
    for (unsigned i = 0; i < 16; ++i) (void)r.input();
    constexpr Index period = 65535;
    std::vector<af::Scalar> outputs(2*period+1, r.constant(-0.0));
    outputs[0] = outputs[period] = outputs[2*period] = p;
    const auto f = r.finalizeAndReset(outputs);
    const af::SparseJacobian plan(f);
    check(plan.nonzeros() == 3 && plan.sweeps() == 3, "Stale sparse visit marker");
    auto w = plan.createWorkspace();
    Buffer values(outputs.size()), entries(3);
    plan.evaluate(w, Buffer(17,4), values, entries);
    check(entries == Buffer{8,8,8} && plan.columnIndices() == Indices{0,0,0}, "Repeated columns");
    for (Index i = 0; i < outputs.size(); ++i) {
        const Index expected = i%period == 0 ? 1 : 0;
        check(plan.rowOffsets()[i+1] - plan.rowOffsets()[i] == expected, "Repeated row offsets");
    }
}

void completeRows() {
    // The first operand alone reaches every input. The unfinished branch
    // shares a singular passive choice with the second output. Dropping
    // the conflict would seed both together and cancel the singularity.
    af::Recorder r;
    const auto x = r.input();
    const auto root = af::sqrt(af::select(x > 0, 0.0, 1.0));
    const auto f = r.finalize({x+root, -root});
    const af::SparseJacobian plan(f);
    check(plan.sweeps() == 2 && plan.nonzeros() == 1, "Missing control conflict");
    auto w = plan.createWorkspace();
    Buffer values(2), entries(1);
    rejects<std::domain_error>([&] { plan.evaluate(w, {1}, values, entries); });
    parity(f, plan, w, {-1});

    // Visit shared siblings and input-only rows with the general traversal.
    const auto y = r.input();
    for (unsigned i = 0; i < 15; ++i) (void)r.input();
    const auto common = af::fma(x,y,x);
    const auto full = r.finalizeAndReset({af::fma(common*common, common, x+y), x, y, common});
    const af::SparseJacobian grouped(full);
    check(grouped.rowOffsets() == Indices{0,2,3,4,6} && grouped.sweeps() == 3, "Full row grouping");
    auto scratch = grouped.createWorkspace();
    Buffer point(17,1);
    point[0] = -2;
    point[1] = 3;
    parity(full, grouped, scratch, point);
}

void maskWidths() {
    for (unsigned count : {2u, 3u, 7u, 8u, 15u, 16u, 17u}) {
        af::Recorder r;
        std::vector<af::Scalar> x;
        for (unsigned i = 0; i < count; ++i) x.push_back(r.input());
        // When available the middle input affects the predicate alone.
        const auto gate = x[count/2] > 0;
        const auto branch = af::select(gate, x.front(), -x.back());
        const auto product = af::fma(x.front(), x.front(), x.back());
        const auto f = r.finalize({branch, product, x.back(), branch, -0.0, x.front()});
        const auto single = r.finalizeAndReset({product});
        for (const auto& model : {f, af::optimize(f), af::deserialize(af::serialize(f)), single}) {
            const af::SparseJacobian plan(model);
            const Index high = count-1;
            if (model.outputCount() == 1) {
                check(plan.sweeps() == 1 && plan.columnIndices() == Indices{0,high},
                      "Single output dependencies");
            } else {
                check(plan.rowOffsets() == Indices{0,2,4,5,7,7,8} &&
                      plan.columnIndices() == Indices{0,high,0,high,high,0,high,0} &&
                      plan.sweeps() == 4, "Incorrect high input bit or branch pattern");
            }
            auto w = plan.createWorkspace();
            Buffer point(count);
            for (double v : {-2.0, -0.0, 0.0, 3.0}) {
                point.front() = -v;
                point.back() = v;
                point[count/2] = v;
                parity(model, plan, w, point);
            }
        }
    }
}

void reorderedColors() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), z = r.input();
    const auto early = y*y;
    const auto middle = z+z;
    const auto late = x*x*x;
    // The highest node of this group is neither the first nor the last
    // row. The second group ends earlier, despite its greater row index.
    const auto f = r.finalize({middle,late,early,y,x,z});
    const af::SparseJacobian plan(f);
    check(plan.sweeps() == 2, "Unexpected grouping of permuted outputs");
    auto w = plan.createWorkspace();
    for (double v : {2.0, -0.0, -1.0}) parity(f, plan, w, {v,-2*v,3*v});
}

void contracts() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto f = r.finalize({x*x, y});
    const af::SparseJacobian plan(f);
    auto old = plan.createWorkspace();
    auto w = std::move(old);
    auto foreign = af::SparseJacobian(f).createWorkspace();
    Buffer in{3, 5}, values{7, 9}, entries{1, 2}, wrong{11};
    auto incompatible = af::CheckpointPlan(r.finalize({x*x,y})).createWorkspace();
    auto source = af::CheckpointPlan(f, 1).createWorkspace();
    auto compact = std::move(source);
    rejects<Invalid>([&] { plan.evaluate(incompatible, in, values, entries); });
    rejects<Invalid>([&] { plan.evaluate(source, in, values, entries); });
    rejects<Invalid>([&] { plan.evaluate(compact, in, values, values); });
    rejects<Invalid>([&] { plan.evaluate(compact, in, values, in); });
    rejects<Invalid>([&] { plan.evaluate(compact, in, wrong, entries); });
    rejects<Invalid>([&] { plan.evaluate(old, in, values, entries); });
    rejects<Invalid>([&] { plan.evaluate(foreign, in, values, entries); });
    rejects<Invalid>([&] { plan.evaluate(w, in, in, entries); });
    rejects<Invalid>([&] { plan.evaluate(w, in, values, in); });
    rejects<Invalid>([&] { plan.evaluate(w, in, values, values); });
    rejects<Invalid>([&] { plan.evaluate(w, wrong, values, entries); });
    rejects<Invalid>([&] { plan.evaluate(w, in, wrong, entries); });
    rejects<Invalid>([&] { plan.evaluate(w, in, values, wrong); });
    check(in == Buffer{3,5} && values == Buffer{7,9} && entries == Buffer{1,2} &&
          wrong == Buffer{11}, "Preflight changed a destination");
    parity(f, plan, w, in);

    af::Recorder passive;
    const auto constant = passive.finalize({-0.0, 4.0});
    const af::SparseJacobian empty(constant);
    check(empty.nonzeros() == 0 && empty.sweeps() == 0, "Constant sweep");
    auto wc = empty.createWorkspace();
    parity(constant, empty, wc, {});
    Buffer same;
    rejects<Invalid>([&] { empty.evaluate(wc, same, values, same); });
}

void errors() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), z = r.input();
    const auto f = r.finalize({x*x, af::sqrt(x), z, y});
    const af::SparseJacobian plan(f);
    auto w = plan.createWorkspace();
    Buffer values(f.outputCount()), entries(plan.nonzeros());
    auto compact = af::CheckpointPlan(f, 1).createWorkspace();
    auto fail = [&](double first) {
        rejects<std::domain_error>([&] { plan.evaluate(compact, {first,1,2}, values, entries); });
        for (double v : values) check(std::isnan(v), "Checkpoint failure prices");
        for (double v : entries) check(std::isnan(v), "Checkpoint failure entries");
        plan.evaluate(compact, {4,1,2}, values, entries);
        check(values[1] == 2 && entries[1] == 0.25, "Checkpoint failure recovery");
        rejects<std::domain_error>([&] { plan.evaluate(w, {first,1,2}, values, entries); });
        for (double v : values) check(std::isnan(v), "Partial prices escaped");
        for (double v : entries) check(std::isnan(v), "Partial derivatives escaped");
        parity(f, plan, w, {4,1,2});
    };
    fail(0);
    fail(-1);
    fail(std::numeric_limits<double>::quiet_NaN());

    // If these two rows were seeded together, opposite contributions at
    // the shared root would hide a derivative error seen by dense replay.
    const auto root = af::sqrt(af::select(z > 0.0, 0.0, 1.0));
    const auto guarded = r.finalize({x+root, y-root});
    const af::SparseJacobian p(guarded);
    check(p.columnIndices() == Indices{0,1}, "Control input acquired a column");
    auto scratch = p.createWorkspace();
    Buffer v(2), g(2);
    rejects<std::domain_error>([&] { p.evaluate(scratch, {1,2,3}, v, g); });
    parity(guarded, p, scratch, {1,2,-3});

    // Independent choices of passive branches must not all conflict.
    const auto independent = r.finalize({x*af::select(z > 0, 1, 2), y*af::select(z <= 0, 3, 4)});
    const af::SparseJacobian grouped(independent);
    check(grouped.sweeps() == 1, "Independent control paths should share a sweep");
    auto groupedWork = grouped.createWorkspace();
    parity(independent, grouped, groupedWork, {1,2,-3});

    // Several components fail in a single group. Match the first output
    // in declaration order even when the reverse graph visits the last first.
    const auto multi = r.finalize({af::sqrt(x), (y * 1e300) * 1e300});
    const af::SparseJacobian ordered(multi);
    auto c = af::CheckpointPlan(multi, 2).createWorkspace();
    rejects<std::domain_error>([&] { ordered.evaluate(c, {0,0,0}, v, g); });
    rejects<std::overflow_error>([&] { ordered.evaluate(c, {1,0,0}, v, g); });
    auto work = ordered.createWorkspace();
    rejects<std::domain_error>([&] { ordered.evaluate(work, {0,0,0}, v, g); });
    rejects<std::overflow_error>([&] { ordered.evaluate(work, {1,0,0}, v, g); });
}
} // namespace

int main() {
    layout();
    sparseGraphs();
    largeDiagonal();
    wraparound();
    completeRows();
    maskWidths();
    reorderedColors();
    contracts();
    errors();
}
