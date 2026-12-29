#include <adjointforge/custom.hpp>
#include <adjointforge/parallel.hpp>
#include <adjointforge/reduction.hpp>
#include "worker_pool.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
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
    failureOrder();
    handoffs();
    groupSums();
}
