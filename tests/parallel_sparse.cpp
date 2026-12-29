#include <adjointforge/parallel.hpp>
#include <adjointforge/custom.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Index = std::size_t;
using Buffer = std::vector<double>;
using Pool = af::ParallelSparseJacobian;
using Invalid = std::invalid_argument;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a parallel sparse Jacobian error");
}

void parity(const af::Function& f, const af::SparseJacobian& plan, Pool& pool, const Buffer& x) {
    const auto n = f.inputCount(), m = f.outputCount();
    Buffer values(m, -999), entries(plan.nonzeros(), -999), dense(m*n);
    auto w = f.createWorkspace();
    w.setInputs(x);
    f.forward(w);
    f.jacobian(w, dense);
    pool.evaluate(x, values, entries);
    for (Index row = 0; row < m; ++row) {
        check(values[row] == w.value(row) && std::signbit(values[row]) == std::signbit(w.value(row)),
              "Incorrect sparse value");
        Index k = plan.rowOffsets()[row];
        const Index end = plan.rowOffsets()[row+1];
        for (Index col = 0; col < n; ++col) {
            const double actual = k != end && plan.columnIndices()[k] == col ? entries[k++] : 0.0;
            check(actual == dense[row*n+col], "Incorrect sparse entry");
        }
        check(k == end, "Unconsumed entries");
    }
}

void checkConcurrentCallers() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), z = r.input(), gate = r.input(), q = r.input();
    const auto shared = af::fma(y, y, y);
    std::vector<af::Scalar> outputs{x, gate, -0.0};
    for (int k = 1; k <= 7; ++k) {
        if (k > 1) outputs.push_back(af::sin(x*k));
        outputs.push_back(shared);
        outputs.push_back(af::select(gate > 0, z*k, -q));
    }
    const auto f = r.finalize(outputs);
    const af::SparseJacobian plan(f);
    check(plan.sweeps() == 7, "Unexpected color count");
    const auto bytes = static_cast<std::uint64_t>(f.nodeCount()) * sizeof(double);
    check(plan.workspaceBytes() == 2*bytes, "Serial sparse workspace size");

    const auto exercise = [&](Pool& pool, double start) {
        for (int i = 0; i < 12; ++i) {
            const auto v = start + i*0.25;
            parity(f, plan, pool, {v, v-1, v+1, i%2 == 0 ? 1.0 : -1.0, v*2});
        }
    };
    Pool first(plan, 3), second(plan, 4, 2);
    check(first.workers() == 3 && first.workspaceBytes() == 4*bytes &&
          second.workers() == 4 && second.workspaceBytes() == 5*bytes, "Pool workspace size");
    auto same = std::async(std::launch::async, [&] { exercise(first, 7); });
    auto other = std::async(std::launch::async, [&] { exercise(second, -7); });
    exercise(first, 0);
    same.get();
    other.get();

    Pool alone(plan, 1), largeGrain(plan, 2, (std::numeric_limits<Index>::max)());
    check(alone.workspaceBytes() == plan.workspaceBytes(), "Caller workspace size");
    exercise(alone, 1);
    exercise(largeGrain, 2);
    for (Index limit : {Index(0), Index(1), Index(7), f.nodeCount()}) {
        const af::CheckpointPlan c(f, limit);
        Pool compact(plan, c, 4), limited(plan, c, 3, 5);
        const auto extra = c.valuePlan().workspaceBytes() +
                           (c.blockCount() == 1 ? 0 : c.blockSize()*sizeof(double));
        check(compact.workspaceBytes() == c.workspaceBytes() + 3*extra &&
              limited.workspaceBytes() == c.workspaceBytes() + 2*extra, "Shared checkpoint storage");
        auto caller = std::async(std::launch::async, [&] { exercise(compact, 7); });
        auto serial = std::async(std::launch::async, [&] { exercise(limited, -3); });
        exercise(compact, -8);
        caller.get();
        serial.get();
    }
}

void contracts() {
    af::Recorder r;
    const auto x = r.input();
    const auto y = r.input();
    const auto f = r.finalize({x*x, x});
    const af::CheckpointPlan checkpoint(f);
    const af::SparseJacobian plan(f);
    rejects<Invalid>([&] { Pool invalid(plan, af::CheckpointPlan(r.finalize({x*x,x})), 1); });
    rejects<Invalid>([&] { Pool invalid(plan, checkpoint, 0); });
    rejects<Invalid>([&] { Pool invalid(plan, checkpoint, 2, 0); });
    rejects<std::length_error>([&] {
        Pool invalid(plan, checkpoint, (std::numeric_limits<Index>::max)());
    });
    rejects<Invalid>([&] { Pool invalid(plan, 0); });
    rejects<Invalid>([&] { Pool invalid(plan, 2, 0); });
    rejects<std::length_error>([&] { Pool invalid(plan, (std::numeric_limits<Index>::max)()); });

    Pool transfer(plan, checkpoint, 1);
    Pool recovered(std::move(transfer));
    check(transfer.workers() == 0 && !transfer.workspaceBytes() &&
          recovered.workspaceBytes() == checkpoint.workspaceBytes(), "Moved checkpoint pool");
    parity(f, plan, recovered, {3, 5});
    Pool original(plan, 3);
    const auto bytes = original.workspaceBytes();
    auto moved = std::move(original);
    Pool pool(plan, 2);
    pool = std::move(moved);
    check(!original.workers() && !moved.workers() && !original.workspaceBytes() &&
          !moved.workspaceBytes() && pool.workers() == 3 && pool.workspaceBytes() == bytes,
          "Moved pool metadata");
    Buffer in{3,5}, values{7,9}, entries{1,2}, wrong{11};
    rejects<std::logic_error>([&] { original.evaluate(in, values, entries); });
    rejects<std::logic_error>([&] { moved.evaluate(in, values, entries); });
    rejects<Invalid>([&] { pool.evaluate(in, in, entries); });
    rejects<Invalid>([&] { pool.evaluate(in, values, in); });
    rejects<Invalid>([&] { pool.evaluate(in, values, values); });
    rejects<Invalid>([&] { pool.evaluate(wrong, values, entries); });
    rejects<Invalid>([&] { pool.evaluate(in, wrong, entries); });
    rejects<Invalid>([&] { pool.evaluate(in, values, wrong); });
    check(in == Buffer{3,5} && values == Buffer{7,9} && entries == Buffer{1,2} &&
          wrong == Buffer{11}, "Validation wrote buffers");
    pool.evaluate(in, values, entries);
    check(values == Buffer{9,3} && entries == Buffer{6,1}, "Recovery after validation");

    const auto diagonal = r.finalize({x*x, y*y});
    const af::SparseJacobian one(diagonal);
    Pool single(one, 3);
    parity(diagonal, one, single, in);

    // A temporary plan can be destroyed before the first replay.
    af::Recorder passive;
    const auto constant = passive.finalize({-0.0, 4.0});
    Pool empty(af::SparseJacobian(constant), 2);
    Pool noSweeps(af::SparseJacobian(constant), af::CheckpointPlan(constant, 1), 2);
    parity(constant, af::SparseJacobian(constant), noSweeps, {});
    Buffer input, result;
    rejects<Invalid>([&] { empty.evaluate(input, values, input); });
    empty.evaluate(input, values, result);
    check(values == Buffer{0,4} && std::signbit(values[0]), "Zero-sweep replay");
}

template<class Error>
void failure(Pool& pool, const af::SparseJacobian& plan, const Buffer& x) {
    Buffer values(plan.rowOffsets().size()-1, 123), entries(plan.nonzeros(), 456);
    rejects<Error>([&] { pool.evaluate(x, values, entries); });
    for (double v : values) check(std::isnan(v), "Partial values after failure");
    for (double v : entries) check(std::isnan(v), "Partial entries after failure");
}

void errors() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), gate = r.input();
    const auto singular = af::sqrt(x);
    const auto huge = af::select(gate > 0, (y*1e300)*1e300, y*y);
    // Color zero overflows on the caller. Color two encounters a domain
    // error in an earlier output, which must take precedence every time.
    const auto f = r.finalize({x, x*x, singular, huge});
    const af::SparseJacobian plan(f);
    check(plan.sweeps() == 3, "Unexpected error fixture coloring");
    for (Index limit : {Index(1), Index(3), f.nodeCount()}) {
        Pool compact(plan, af::CheckpointPlan(f, limit), 3);
        failure<std::domain_error>(compact, plan, {0,0,1});
        failure<std::overflow_error>(compact, plan, {1,0,1});
        failure<std::domain_error>(compact, plan, {-1,0,1});
        parity(f, plan, compact, {4,0,-1});
    }
    Pool pool(plan, 3);
    for (int i = 0; i < 6; ++i) {
        failure<std::domain_error>(pool, plan, {0,0,1});
        failure<std::domain_error>(pool, plan, {0,0,-1});
        failure<std::overflow_error>(pool, plan, {1,0,1});
        parity(f, plan, pool, {4,0,-1});
    }
    failure<std::domain_error>(pool, plan, {-1,0,1});
    failure<std::overflow_error>(pool, plan, {1e200,0,1});
    failure<std::domain_error>(pool, plan, {1,0,std::numeric_limits<double>::quiet_NaN()});
    parity(f, plan, pool, {9,0,-1});

    // Swap error precedence. The first failing output is still on a worker.
    const auto other = r.finalize({y, y*y, huge, singular});
    const af::SparseJacobian swapped(other);
    Pool reversed(swapped, 3);
    failure<std::overflow_error>(reversed, swapped, {0,0,1});
    parity(other, swapped, reversed, {1,0,-1});

    // A derivative can be singular even for a graph with no CSR entries.
    const auto root = af::sqrt(af::select(gate > 0, 0.0, 1.0));
    const auto guarded = r.finalize({root, -root});
    const af::SparseJacobian guards(guarded);
    check(guards.sweeps() == 2 && !guards.nonzeros(), "Guard coloring");
    Pool control(guards, 2);
    failure<std::domain_error>(control, guards, {1,0,1});
    parity(guarded, guards, control, {1,0,-1});
    Pool compact(guards, af::CheckpointPlan(guarded, 2), 2);
    failure<std::domain_error>(compact, guards, {1,0,1});
    parity(guarded, guards, compact, {1,0,-1});

    // A worker throws from a custom derivative. All workers must finish
    // before error recovery reuses the caller's checkpoint boundaries.
    const af::CustomUnary routine([](double v) { return v*v; }, [](double v) {
        if (v == 0) throw std::range_error("No derivative");
        return 2*v;
    });
    const auto custom = r.finalizeAndReset({x*x, x+y, routine(x), routine(y), x+y*y});
    const af::SparseJacobian callbacks(custom);
    Pool mixed(callbacks, af::CheckpointPlan(custom, 2), 3);
    failure<std::range_error>(mixed, callbacks, {0,1,0});
    parity(custom, callbacks, mixed, {2,3,1});
}
} // namespace

int main() {
    checkConcurrentCallers();
    contracts();
    errors();
}
