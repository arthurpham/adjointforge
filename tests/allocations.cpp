#include <adjointforge/second_order.hpp>
#include <adjointforge/compact.hpp>
#include <adjointforge/custom.hpp>
#include <adjointforge/registry.hpp>
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/sparse.hpp>
#include <adjointforge/batch.hpp>
#ifdef AF_TEST_ACCELERATION
#include "../examples/repeated.hpp"
#include <adjointforge/cache.hpp>
#include <adjointforge/parallel.hpp>
#include <adjointforge/reduction.hpp>
#endif
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

// Count allocations on both the caller and the persistent worker.
namespace {
std::atomic<std::size_t> allocations{0};
thread_local unsigned failOn = 0;
thread_local std::size_t packedBytes = 0;
}

void* operator new(std::size_t size) {
    if (failOn && --failOn == 0) throw std::bad_alloc();
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t align) {
    if (failOn && --failOn == 0) throw std::bad_alloc();
    ++allocations;
    if (align == std::align_val_t{64}) packedBytes += size;
    const auto alignment = static_cast<std::size_t>(align);
#ifdef _WIN32
    void* p = _aligned_malloc(size ? size : 1, alignment);
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, size ? size : 1) != 0) throw std::bad_alloc();
#endif
    if (!p) throw std::bad_alloc();
    // Fresh packed arrays cannot depend on zeroed pages from the OS.
    // All-one bytes turn any missed double initialization into a NaN.
    return std::memset(p, 0xff, size);
}

void* operator new[](std::size_t size, std::align_val_t align) {
    return ::operator new(size, align);
}
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t align) noexcept { ::operator delete(p, align); }
void operator delete(void* p, std::size_t, std::align_val_t align) noexcept { ::operator delete(p, align); }
void operator delete[](void* p, std::size_t, std::align_val_t align) noexcept { ::operator delete(p, align); }

// An operation can append passive operands before its own node. Fill the
// recording to make the growth allocation fail after each possible prefix.
bool literalRollback(std::size_t spare) {
    namespace af = adjointforge;
    af::Recorder r;
    r.reserveNodes(8);
    const auto x = r.input();
    while (r.nodeCapacity() - r.nodeCount() > spare) r.constant(0.0);
    const auto before = r.nodeCount();
    try {
        failOn = 1;
        (void)af::fma(2.0, x, 1.0);
        failOn = 0;
        return false;
    } catch (const std::bad_alloc&) {
        failOn = 0;
    }
    if (r.nodeCount() != before) return false;
    const auto result = r.evaluate(af::fma(2.0, x, 1.0), {3});
    return result.value == 7 && result.gradient[0] == 2;
}

// Fail every allocation, including registration and the node after the
// literal. Preserve any previous use of the same captured rule.
bool ruleRollback(bool prior) {
    namespace af = adjointforge;
    for (unsigned attempt = 1; attempt <= 64; ++attempt) {
        af::Recorder r;
        r.reserveNodes(8);
        const auto x = r.input();
        auto saved = x;
        std::weak_ptr<const double> capture;
        {
            auto k = std::make_shared<const double>(3.0);
            capture = k;
            const af::CustomBinary rule([k](double a, double b) { return *k*a+b; },
                [k](double, double) { return af::CustomBinary::Gradient{*k, 1.0}; });
            if (prior) saved = rule(x,x);
            while (r.nodeCapacity() - r.nodeCount() > 1) r.constant(0.0);
            const auto before = r.nodeCount();
            try {
                failOn = attempt;
                const auto y = rule(x, 1.0);
                failOn = 0;
                const auto result = r.evaluate(y, {2.0});
                return attempt > 1 && result.value == 7 && result.gradient[0] == 3;
            } catch (const std::bad_alloc&) {
                failOn = 0;
            }
            if (r.nodeCount() != before) return false;
        }
        if (capture.expired() == prior) return false;
        const auto result = r.evaluate(saved, {2.0});
        if (result.value != (prior ? 8 : 2) || result.gradient[0] != (prior ? 4 : 1))
            return false;
    }
    return false;
}

// Fail each ordinary allocation in a call. A failed import must neither
// retain a new rule nor remove one already used by the target recording.
bool callRollback() {
    namespace af = adjointforge;
    for (unsigned attempt = 1; attempt <= 64; ++attempt) {
        af::Recorder r;
        const af::CustomUnary shared([](double x) { return x*x; }, [](double x) { return 2*x; });
        const auto x = r.input(), saved = shared(x);
        std::weak_ptr<const double> capture;
        {
            af::Recorder source;
            auto p = std::make_shared<const double>(2.0);
            capture = p;
            const af::CustomUnary fresh([p](double v) { return v + *p; }, [](double) { return 1.0; });
            const auto a = source.input(), b = source.input();
            auto y = fresh(shared(a) + b);
            for (int i = 0; i < 32; ++i) y += a;
            const auto f = source.finalize(y);
            try {
                failOn = attempt;
                const auto out = r.call(f, {x, 1.0});
                failOn = 0;
                return attempt > 1 && r.evaluate(out[0], {2}).value == 71;
            } catch (const std::bad_alloc&) {
                failOn = 0;
            }
        }
        if (!capture.expired() || r.nodeCount() != 2 || r.evaluate(saved, {2}).value != 4)
            return false;
    }
    return false;
}

// Fail every preflight allocation in turn. Both the transferred and
// replacement buffers must leave the original graph usable on failure.
bool finishRollback(std::size_t capacity) {
    namespace af = adjointforge;
    const af::CustomUnary sq([](double x) { return x*x; }, [](double x) { return 2*x; });
    for (unsigned attempt = 1; attempt <= 64; ++attempt) {
        af::Recorder r;
        r.reserveNodes(capacity);
        const auto x = r.input(), p = sq(x);
        const auto y = r.input();
        const auto price = p+y;
        try {
            failOn = attempt;
            const auto model = r.finalizeAndReset({price, -0.0, x});
            failOn = 0;
            auto w = model.createWorkspace();
            w.setInputs({2,3});
            model.forward(w);
            return attempt > 1 && !r.nodeCount() && w.value() == 7;
        } catch (const std::bad_alloc&) {
            failOn = 0;
        }
        if (r.nodeCount() != 4 || r.evaluate(price, {2,3}).value != 7) return false;
        // A different output must clear any reachability marks from the retry.
        const auto model = r.finalizeAndReset(x+y);
        if (model.nodeCount() != 3 || model.customFunctionCount() != 0) return false;
    }
    return false;
}

int main() {
    for (std::size_t spare = 0; spare <= 2; ++spare)
        if (!literalRollback(spare)) return 1;
    if (!ruleRollback(false) || !ruleRollback(true)) return 1;
    if (!callRollback() || !finishRollback(6) || !finishRollback(64)) return 1;
    adjointforge::Recorder recorder;
    auto x = recorder.input();
    auto y = recorder.input();
    const auto f = recorder.finalize({x * y, x + y});
    auto w = f.createWorkspace();
    auto lean = f.createWorkspace(adjointforge::WorkspaceMode::valuesOnly);

    const std::vector<double> inputs{1, 2, 3, 4};
    std::vector<double> values(4), gradients(4);
    std::vector<double> matrix(4);
    const std::vector<double> direction{2.0, -1.0};
    std::vector<double> derivative(2);
#ifdef AF_TEST_ACCELERATION
    const adjointforge::Accelerator accelerated(f);
    auto scratch = accelerated.createWorkspace();
    adjointforge::AcceleratorCache plans(3);
    constexpr auto target = adjointforge::Backend::automatic;
    constexpr auto mode = adjointforge::Compilation::jit;
    const auto native = plans.get(f, target, mode);
    const auto hvp = plans.getHvp(f, target, mode);
    auto hwork = hvp.createWorkspace();
    repeated::Batch recurrence(17, 1);
    const std::vector<double> payments(17, 2.0);
    auto sharedReverse = hvp.firstOrder().createWorkspace();
    auto sharedForward = hvp.jvp().createWorkspace();
    const auto jvp = plans.getJvp(f, target, mode);
    auto jwork = jvp.createWorkspace();
    std::vector<double> tangents(34);
    std::vector<double> selected(17), products(34);
    adjointforge::LoopReducer reduce(native, 1, {4, 2, 0});
    adjointforge::Aggregation layout;
    layout.addCumulativeCounts(0, {8.0, 9.0, 10.0});
    layout.addSquaredProduct(1, 0);
    adjointforge::LoopReducer aggregate(native, 1, {4, 2, 0}, layout);
    adjointforge::Recorder chain;
    auto balance = chain.input();
    const auto payment = chain.input();
    for (int step = 0; step < 512; ++step) balance = balance*0.5 + payment;
    const adjointforge::Accelerator projection(chain.finalizeAndReset(balance), target, mode);
    adjointforge::LoopReducer sliced(projection, 1, {5, 3, 0});
    // Account for actual aligned allocations, including the scalar
    // backend. Recovery must fit in these same numeric arrays.
    packedBytes = 0;
    auto projectionWork = projection.createWorkspace();
    if (packedBytes != projection.workspaceBytes()) return 1;
    auto valueScratch = projection.createWorkspace(adjointforge::WorkspaceMode::valuesOnly);
    if (packedBytes != projection.workspaceBytes() +
                       projection.workspaceBytes(adjointforge::WorkspaceMode::valuesOnly)) return 1;
    packedBytes = 0;
    auto directionalScratch = jvp.createWorkspace();
    auto curvatureScratch = hvp.createWorkspace();
    if (packedBytes != jvp.workspaceBytes() + hvp.workspaceBytes()) return 1;
    for (unsigned fail : {1u, 2u}) {
        failOn = fail;
        try {
            (void)projection.createWorkspace();
            return 1;
        } catch (const std::bad_alloc&) {
            failOn = 0;
        }
    }
    auto prepared = native.createWorkspace();
    auto forward = native.createWorkspace(adjointforge::WorkspaceMode::valuesOnly);
    std::vector<double> scenarios(34, 3.0), prices(34), deltas(34);
#endif
    const std::vector<double> seeds{1.0, 2.0, 2.0, -1.0};
    const adjointforge::BatchView batch{2, {inputs.data(), inputs.size()}, {values.data(), values.size()}};
    const adjointforge::BufferView risk{gradients.data(), gradients.size()};
    const adjointforge::SecondOrder model(f);
    auto second = model.createWorkspace();
    std::vector<double> point{1, 3}, product(2);
    const adjointforge::ValuePlan compact(f);
    auto minimal = compact.createWorkspace();
    auto dual = compact.createJvpWorkspace();
    const adjointforge::CheckpointPlan checkpoint(f, 1);
    auto blocks = checkpoint.createWorkspace();
    auto checkpointSecond = checkpoint.createHvpWorkspace();
    const adjointforge::SparseJacobian sparse(f);
    auto sparseScratch = sparse.createWorkspace();
    std::vector<double> entries(sparse.nonzeros()), totals(f.outputCount());
#ifdef AF_TEST_ACCELERATION
    adjointforge::ParallelSparseJacobian parallelSparse(sparse, 2);
    adjointforge::ParallelSparseJacobian checkpointSparse(sparse, checkpoint, 2);
    adjointforge::ParallelEvaluator compactPool(compact, 2), reversePool(checkpoint, 2);
    adjointforge::ParallelJvpEvaluator dualPool(compact, 2);
    adjointforge::ParallelHvpEvaluator secondPool(checkpoint, 2);
    parallelSparse.evaluate(point, totals, entries);
    checkpointSparse.evaluate(point, totals, entries);
#endif
    const adjointforge::CustomUnary square([](double a) { return a*a; },
        [](double a) { return 2*a; }, [](double) { return 2.0; });
    const auto custom = recorder.finalize(square(x) + y);
    adjointforge::CustomRegistry registry;
    registry.bind(1, square);
    std::vector<std::uint8_t> archive(adjointforge::serializedSize(f));
    std::vector<std::uint8_t> customArchive(adjointforge::serializedSize(custom));
    const adjointforge::CheckpointPlan customPlan(custom, 1);
    auto customWorkspace = customPlan.createHvpWorkspace();
    adjointforge::Recorder reserved;
    reserved.reserveNodes(6145);
    const auto recordingStart = allocations.load();
    auto input = reserved.input(), accumulated = input;
    for (int i = 0; i < 2048; ++i) accumulated += input * 0.5;
    if (allocations.load() != recordingStart || reserved.nodeCount() != 6145) return 1;
    const auto before = allocations.load();
    for (int i = 1; i <= 1000; ++i) {
        if (adjointforge::serializeInto(f, archive.data(), archive.size()) != archive.size() ||
            registry.serializeInto(custom, customArchive.data(), customArchive.size()) !=
                customArchive.size()) return 1;
        point[0] = i;
        customPlan.evaluateHvp(customWorkspace, point, direction, derivative, product);
        if (derivative[0] != 2*i || derivative[1] != 1 || product[0] != 4 || product[1]) return 1;
        model.evaluate(second, point, direction, derivative, product);
        if (product[0] != -1 || product[1] != 2) return 1;
        const double value = checkpoint.evaluateHvp(checkpointSecond, point, direction, derivative, product);
        if (value != 3*i || derivative[0] != 3 || derivative[1] != i) return 1;
        if (product[0] != -1 || product[1] != 2) return 1;
        checkpoint.hessian(checkpointSecond, point, matrix);
        if (matrix[0] != 0 || matrix[1] != 1 || matrix[2] != 1 || matrix[3] != 0) return 1;
        checkpoint.jacobian(blocks, point, totals, matrix);
        if (totals[0] != 3*i || totals[1] != i+3 || matrix[0] != 3 || matrix[1] != i ||
            matrix[2] != 1 || matrix[3] != 1) return 1;
        model.hessian(second, point, matrix);
        if (matrix[0] != 0 || matrix[1] != 1 || matrix[2] != 1 || matrix[3] != 0) return 1;
        w.setInputs({double(i), 3.0});
        f.forward(w);
        if (w.value() != i * 3.0) return 1;
        f.jvp(w, direction, derivative);
        if (derivative[0] != 6 - i || derivative[1] != 1) return 1;
        compact.evaluateJvp(dual, point, direction, totals, derivative);
        if (totals[0] != i*3.0 || totals[1] != i+3.0) return 1;
        if (derivative[0] != 6 - i || derivative[1] != 1) return 1;
        f.jacobian(w, matrix);
        sparse.evaluate(sparseScratch, point, totals, entries);
        if (entries != matrix || totals[0] != i*3.0 || totals[1] != i+3.0) return 1;
        sparse.evaluate(blocks, point, totals, entries);
        if (entries != matrix || totals[0] != i*3.0 || totals[1] != i+3.0) return 1;
        if (matrix[0] != 3 || matrix[1] != i || matrix[2] != 1 || matrix[3] != 1) return 1;
#ifdef AF_TEST_ACCELERATION
        if (i <= 32) {
            parallelSparse.evaluate(point, totals, entries);
            if (entries != matrix || totals[0] != i*3.0 || totals[1] != i+3.0) return 1;
            checkpointSparse.evaluate(point, totals, entries);
            if (entries != matrix || totals[0] != i*3.0 || totals[1] != i+3.0) return 1;
        }
#endif
        f.reverse(w);
        if (w.gradient(1) != i) return 1;
        f.reverse(w, {1.0, 2.0});
        if (w.gradient(0) != 5.0 || w.gradient(1) != i + 2.0) return 1;
    }
    adjointforge::evaluateBatchVjp(f, w, batch, {seeds.data(), seeds.size()}, risk);
    if (gradients[0] != 4 || gradients[3] != 5) return 1;
    adjointforge::evaluateBatchVjp(f, w, inputs, 2, values, seeds, gradients);
    if (gradients[0] != 4 || gradients[1] != 3 || gradients[2] != 7 || gradients[3] != 5) return 1;
    checkpoint.evaluateBatchVjp(blocks, inputs, 2, values, seeds, gradients);
    if (gradients[0] != 4 || gradients[3] != 5) return 1;
    checkpoint.evaluateBatch(blocks, batch, risk);
    if (values[2] != 12 || gradients[0] != 2 || gradients[3] != 3) return 1;
    compact.evaluate(minimal, point, derivative);
    if (derivative[0] != 3000 || derivative[1] != 1003) return 1;
    compact.evaluateBatch(minimal, batch);
    if (values[0] != 2 || values[2] != 12) return 1;
    adjointforge::evaluateBatch(f, lean, inputs, 2, values);
    adjointforge::evaluateBatch(f, w, inputs, 2, values, &gradients);
    if (values[2] != 12 || gradients[0] != 2 || gradients[3] != 3) return 1;
#ifdef AF_TEST_ACCELERATION
    for (int pass = 0; pass < 3; ++pass) {
        projection.evaluate(projectionWork, {17, {scenarios.data(), 34}, {prices.data(), 17}},
                            {deltas.data(), 34});
        if (prices[0] != 6 || prices[16] != 6 || deltas[1] != 2 || deltas[33] != 2) return 1;
    }
    double delta = 0.0;
    const adjointforge::ReductionResult reduced{{prices.data(), 2}, {&delta, 1}};
    reduce.reduce(17, {scenarios.data(), 1}, {scenarios.data(), 17}, reduced);
    if (prices[0] != 153 || prices[1] != 102 || delta != 51) return 1;
    reduce.reduceGenerated(35, {scenarios.data(), 1},
        [](std::size_t, std::size_t n, adjointforge::BufferView tile) {
            std::fill_n(tile.data, n, 2.0);
        }, reduced);
    if (prices[0] != 210 || prices[1] != 175 || delta != 70) return 1;
    const auto paths = 5*128*projection.width() + 1;
    sliced.reduceGenerated(paths, {scenarios.data(), 1},
        [](std::size_t, std::size_t n, adjointforge::BufferView tile) {
            std::fill_n(tile.data, n, 3.0);
        }, {{prices.data(), 1}, {&delta, 1}});
    if (prices[0] != 6.0*paths || delta != 0x1p-512*paths) return 1;
    aggregate.reduce(17, {scenarios.data(), 1}, {scenarios.data(), 17}, {{prices.data(), 4}, {&delta, 1}});
    if (prices[0] != 0 || prices[1] != 17 || prices[2] != 17 ||
        prices[3] != 17*54*54 || delta != 51) return 1;
    recurrence.reset(payments, payments);
    recurrence.advance(hvp, hwork);
    recurrence.advance(hvp, hwork);
    if (recurrence.values()[0] != 8 || recurrence.gradients()[9] != 12 ||
        recurrence.products()[16] != 24) return 1;
    hvp.firstOrder().evaluate(sharedReverse, scenarios, 17, prices, &deltas);
    hvp.jvp().evaluate(sharedForward, scenarios, scenarios, 17, prices, tangents);
    if (prices[0] != 9 || deltas[0] != 3 || tangents[0] != 18 || tangents[33] != 6) return 1;
    // A hit moves the entry to the front without allocating a new list node.
    plans.get(f, target, mode).evaluate(prepared, scenarios, 17, prices);
    plans.getHvp(f, target, mode).hessian(hwork, point, matrix);
    if (plans.stats().hits != 2 || prices[0] != 9) return 1;
    plans.getJvp(f, target, mode).evaluate(jwork, scenarios, scenarios, 17, prices, tangents);
    if (plans.stats().hits != 3 || tangents[0] != 18 || tangents[33] != 6) return 1;
    if (matrix[0] != 0 || matrix[1] != 1 || matrix[2] != 1 || matrix[3] != 0) return 1;
    hvp.evaluate(hwork, scenarios, scenarios, 17, selected, deltas, products);
    if (selected[0] != 9 || products[0] != 3 || products[33] != 3) return 1;
    compactPool.evaluate(scenarios, 17, prices);
    reversePool.evaluate(scenarios, 17, prices, &deltas);
    dualPool.evaluate(scenarios, scenarios, 17, prices, tangents);
    secondPool.evaluate(scenarios, scenarios, 17, selected, deltas, products);
    if (prices[33] != 6 || deltas[0] != 3 || tangents[32] != 18 || products[33] != 3) return 1;
    accelerated.evaluate(scratch, scenarios, 17, prices, &deltas);
    if (prices[0] != 9 || deltas[33] != 3) return 1;
    const adjointforge::BatchView packed{17, {scenarios.data(), 34}, {prices.data(), 34}};
    native.evaluateVjp(prepared, packed, packed.inputs, {deltas.data(), 34});
    if (prices[0] != 9 || deltas[33] != 12) return 1;
    native.evaluate(forward, scenarios, 17, prices);
    if (prices[0] != 9 || prices[33] != 6) return 1;
    native.evaluateVjp(prepared, scenarios, 17, prices, scenarios, deltas);
    if (prices[0] != 9 || deltas[33] != 12) return 1;
    native.evaluate(prepared, scenarios, 17, prices, &deltas);
    if (prices[0] != 9 || deltas[33] != 3) return 1;
#endif
    const auto extra = allocations.load() - before;
    if (extra != 0) {
        std::cerr << "Prepared replay allocated " << extra << " times\n";
        return 1;
    }
}
