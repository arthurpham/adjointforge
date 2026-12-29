#include <adjointforge/custom.hpp>
#include <adjointforge/parallel.hpp>
#include <adjointforge/reduction.hpp>
#include "worker_pool.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Buffer = std::vector<double>;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

// Inspect whole partitions without allocating a row array. A fixed-size
// trace also covers row counts close to SIZE_MAX on 32-bit machines.
struct Trace {
    using Range = std::pair<Size, Size>;
    std::array<Range, 64> seen{};
    Size count = 0;
};

struct Recorder {
    void evaluateRange(Trace& scratch, const Size&, Size begin, Size end) const {
        scratch.seen.at(scratch.count++) = {begin, end};
    }
};

// Hold a request in a sleeping worker's queue with no consumer running.
// Exercise both ways to claim it and ensure delayed events cannot replay it.
void pending() {
    using Pool = af::detail::WorkerPool<Recorder, Trace, Size>;
    Pool::Worker w(Trace{});
    const Size rows = 32;
    Pool::Dispatch first(rows, rows, 1, 2, 2), second(rows, rows, 1, 2, 2);
    check(!w.reclaim(), "Claimed an empty request");
    check(w.post(&first), "New worker was not given a wakeup");
    check(w.reclaim(), "Could not take pending work");
    check(!w.reclaim(), "Claimed the same request twice");
    check(w.post(&second), "Lost initial wakeup");
    check(w.take(false) == &second, "Late wakeup reused an old dispatch");
    check(!w.reclaim(), "Stole a running chunk");
    check(!w.post(&first), "Polling worker was sent an unnecessary wakeup");
    check(!w.reclaim() && w.take(true) == &first, "Intercepted a polling worker");
    w.post(nullptr);
    check(w.take(true) == nullptr, "Stop request lost");
}

// Simulate workers that have not started yet. No scheduling or timing
// assumption is needed to exercise the caller's completion path.
void delayedWorkers() {
    struct MayFail {
        void evaluateRange(Trace& scratch, const Size& bad, Size begin, Size end) const {
            scratch.seen.at(scratch.count++) = {begin, end};
            if (begin >= bad) throw begin;
        }
    };
    using Pool = af::detail::WorkerPool<MayFail, Trace, Size>;
    Pool pool(MayFail{}, 1, 8, [](Size) { return Trace{}; });
    for (Size i = 1; i < 4; ++i) pool.workers.emplace_back(Trace{});
    for (Size n : {35u, 32u}) {
        for (auto& worker : pool.workers) worker.scratch.count = 0;
        check(!pool.dispatch(n, n, 4), "Caller could not complete pending chunks");
        for (Size i = 0; i < 4; ++i) {
            auto& w = pool.workers[i];
            const Trace::Range expected{8*i, i == 3 ? n : 8*(i+1)};
            check(w.scratch.count == 1 && w.scratch.seen[0] == expected, "Wrong pending range");
            check(!w.reclaim(), "Pending chunk remained posted after return");
        }
    }
    const Size bad = 8, rows = 32;
    const auto* failed = pool.dispatch(bad, rows, 4);
    check(failed && failed->begin == bad, "Wrong failure in pending chunks");
    try {
        std::rethrow_exception(failed->error);
    } catch (Size begin) {
        check(begin == bad, "Incorrect deferred exception");
    }
    check(!pool.dispatch(rows, rows, 4), "Stale failure in pending chunks");
}

// A delayed worker may still be waking up when the next call arrives.
// Alternate active counts, scalar tails and split queues. Check every
// contribution without making the outcome depend on thread scheduling.
void oncePerRow() {
    using Counts = std::array<std::atomic<Size>, 513>;
    Counts rows;
    for (auto& count : rows) count.store(0);
    struct Model {
        Counts& visits;
        void evaluateRange(Size&, const Size&, Size begin, Size end) const {
            for (Size i = begin; i < end; ++i)
                visits.at(i).fetch_add(1, std::memory_order_relaxed);
        }
    };
    af::detail::WorkerPool<Model, Size, Size> pool(Model{rows}, 4, 8, [](Size) { return Size{0}; });
    const Size shapes[] = {32, 16, 24, 513, 25, 0, 17, 7};
    for (Size pass = 0; pass < 256; ++pass) {
        if (pass % 16 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        for (auto n : shapes) {
            check(!pool.dispatch(n, n, 4), "Unexpected error in row counter");
            for (Size i = 0; i < rows.size(); ++i)
                check(rows[i].exchange(0) == (i < n ? 1u : 0u), "Missing or duplicate row");
        }
    }
}

void ranges(Size grain, Size width) {
    af::detail::WorkerPool<Recorder, Trace, Size> pool(Recorder{}, 4, grain, [](Size) { return Trace{}; });
    const auto maximum = (std::numeric_limits<Size>::max)();
    for (Size rows : {Size{0}, Size{1}, Size{19}, Size{82}, Size{129}, Size{1027}, maximum-3, maximum}) {
        for (auto& worker : pool.workers) worker.scratch.count = 0;
        check(!pool.dispatch(rows, rows, width), "Dispatch failed");
        std::vector<Trace::Range> chunks;
        Size used = 0;
        for (const auto& worker : pool.workers) {
            const auto& trace = worker.scratch;
            if (trace.count) ++used;
            for (Size i = 0; i < trace.count; ++i) chunks.push_back(trace.seen[i]);
        }
        const Size blocks = 1 + (grain-1)/width;
        const Size expected = (std::max)(Size{1}, (std::min)(Size{4}, rows/width/blocks));
        check(used == expected, "Incorrect number of eligible workers");
        check(pool.workers.front().scratch.seen[0].first == 0, "Caller lost first chunk");
        std::sort(chunks.begin(), chunks.end());
        Size next = 0;
        for (const auto& chunk : chunks) {
            const auto begin = chunk.first, end = chunk.second;
            check(begin == next && begin <= end && end <= rows, "Gap or overlap");
            check(begin%width == 0 && (end == rows || end%width == 0), "Split SIMD block");
            if (used > 1) check((end-begin)/width >= blocks, "Sub-grain chunk");
            next = end;
        }
        check(next == rows, "Dropped final row");
    }
}

struct Failure { Size row; };

void failureOrder() {
    // Move the first exception across many chunks. A later exception
    // can finish first. Invalidate the suffix only after the join.
    af::CustomUnary routine([](double x) {
        if (x < 0) throw Failure{static_cast<Size>(-x)};
        return x*x;
    }, [](double x) { return 2*x; });
    af::Recorder r;
    const auto f = r.finalize(routine(r.input()));
    af::ParallelEvaluator pool(af::Accelerator(f, af::Backend::scalar), 4,
                               af::WorkspaceMode::valuesAndGradients, 2);
    constexpr Size rows = 263;
    Buffer x(rows), y(rows), g(rows);
    for (Size i = 0; i < rows; ++i) x[i] = static_cast<double>(i+1);
    for (Size bad = 1; bad < rows-16; bad += 7) {
        x[bad] *= -1;
        x[bad+15] *= -1;
        try {
            pool.evaluate(x, rows, y, &g);
            throw std::runtime_error("Missed worker failure");
        } catch (const Failure& error) {
            check(error.row == bad+1, "Incorrect error precedence");
        }
        for (Size i = 0; i < rows; ++i) {
            if (i < bad) check(y[i] == x[i]*x[i] && g[i] == 2*x[i], "Invalid batch prefix");
            else check(std::isnan(y[i]) && std::isnan(g[i]), "Unfinished error suffix");
        }
        x[bad] *= -1;
        x[bad+15] *= -1;
        pool.evaluate(x, rows, y, &g);
        for (Size i = 0; i < rows; ++i)
            check(y[i] == x[i]*x[i] && g[i] == 2*x[i], "Reuse after exception");
    }
}

void handoffs() {
    af::Recorder r;
    auto x = r.input();
    const auto f = r.finalize({x*x, -x});
    af::ParallelEvaluator pool(af::Accelerator(f), 6, af::WorkspaceMode::valuesAndGradients, 16);
    Buffer input(881), values(2*input.size()), g(input.size());
    const Size cases[]{0, 7, 32, 96, 95, 881, 1, 49, 80, 777, 33};
    for (Size pass = 0; pass < 1000; ++pass) {
        const Size rows = cases[pass % (sizeof(cases)/sizeof(cases[0]))];
        const double v = static_cast<double>(pass);
        std::fill_n(input.data(), rows, v);
        pool.evaluate({rows, {input.data(), rows}, {values.data(), 2*rows}}, {g.data(), rows});
        for (Size i = 0; i < rows; ++i)
            check(values[2*i] == v*v && values[2*i+1] == -v && g[i] == 2*v, "Stale request");
    }
}

void groupSums() {
    af::Recorder r;
    auto scale = r.input(), price = r.input();
    constexpr Size rows = 1031, groups = 67;
    const double shared = 1.125;
    Buffer inputs(rows);
    for (Size i = 0; i < rows; ++i) inputs[i] = std::sin(static_cast<double>(i));
    for (Size outputs : {1u, 15u, 16u}) {
        const af::Accelerator a(r.finalize(std::vector<af::Scalar>(outputs, price*scale)),
                                af::Backend::automatic, af::Compilation::jit);
        Buffer expected;
        for (Size workers : {1u, 2u, 4u}) {
            af::LoopReducer reducer(a, 1, {groups, workers, 0});
            Buffer result((groups+1)*(outputs+1));
            auto* start = result.data();
            reducer.reduce(rows, {&shared, 1}, {inputs.data(), inputs.size()},
                           {{start, outputs}, {start+outputs, 1}, {start+outputs+1, groups*outputs},
                            {start+outputs+1+groups*outputs, groups}});
            if (workers == 1) expected = result;
            else check(result == expected, "Group fold depends on chunk ownership");
        }
    }
}
} // namespace

int main() {
    for (Size width : {1u, 2u, 4u, 8u}) {
        ranges(1, width);
        ranges(13, width);
        ranges((std::numeric_limits<Size>::max)(), width);
    }
    pending();
    delayedWorkers();
    oncePerRow();
    failureOrder();
    handoffs();
    groupSums();
}
