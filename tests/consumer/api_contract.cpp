#include <adjointforge/adjointforge.hpp>
#include <adjointforge/custom.hpp>
#include <adjointforge/batch.hpp>
#include <adjointforge/compact.hpp>
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/second_order.hpp>
#include <adjointforge/serialization.hpp>
#include <adjointforge/registry.hpp>
#include <adjointforge/sparse.hpp>
#if defined(EXPECT_ACCELERATION) && EXPECT_ACCELERATION
#include <adjointforge/acceleration.hpp>
#include <adjointforge/cache.hpp>
#include <adjointforge/hvp.hpp>
#include <adjointforge/parallel.hpp>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
namespace af = adjointforge;
using Data = std::vector<double>;

static_assert(std::is_convertible_v<double, af::Scalar>);
static_assert(!std::is_convertible_v<af::Scalar, double>);

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class Call>
void rejects(Call call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected an exception");
}

af::Function record() {
    af::Recorder recorder;
    const af::Scalar x = recorder.input();
    const af::Scalar y = recorder.input();
    const auto model = recorder.finalizeAndReset({x * y, x - y});
    check(recorder.nodeCount() == 0, "Recorder reset");
    rejects<std::logic_error>([&] { (void)(x + y); });
    return model;
}

void replay(const af::Function& f) {
    static_assert(std::is_same_v<decltype(f.workspaceBytes()), std::uint64_t>);
    af::Workspace w = f.createWorkspace();
    w.setInputs({3, 2});
    f.forward(w);
    check(w.value() == 6 && w.value(1) == 1, "Output order");
    f.reverse(w, 1);
    check(w.gradient(0) == 1 && w.gradient(1) == -1, "Output index");
    rejects<std::invalid_argument>([&] { f.reverse(w, {1.0}); });
    rejects<std::logic_error>([&] { (void)w.gradient(0); });
    check(w.value() == 6, "Forward result after invalid seeds");
    f.reverse(w, {2.0, -1.0});
    check(w.gradient(0) == 3 && w.gradient(1) == 7, "Weighted reverse");
    Data changes(2);
    f.jvp(w, {1, 2}, changes);
    check(changes == Data{8, -1}, "Directional derivative");

    const af::CustomUnary square([](double t) { return t*t; }, [](double t) { return 2*t; },
                                 [](double) { return 2.0; });
    af::Recorder recorder;
    const auto custom = recorder.finalize(square(recorder.input()));
    af::CustomRegistry registry;
    registry.bind(17, square);
    std::vector<std::uint8_t> archive(af::serializedSize(custom), 0xff);
    check(registry.serializeInto(custom, archive.data(), archive.size()) == archive.size() &&
          registry.serialize(custom) == archive, "Custom archive");
    const auto restored = registry.deserializeFrom(archive.data(), archive.size());
    af::Recorder outer;
    const auto input = outer.input();
    const auto result = outer.call(restored, {input + 1});
    const auto composed = outer.evaluate(result.at(0), {3});
    check(composed.value == 16 && composed.gradient == Data{8}, "Recorded function call");
    auto workspace = restored.createWorkspace();
    workspace.setInputs({4});
    restored.forward(workspace);
    restored.reverse(workspace);
    check(custom.customFunctionCount() == 1 && workspace.value() == 16 &&
          workspace.gradient(0) == 8, "Custom function");

    const af::ValuePlan compact(f);
    auto dual = compact.createJvpWorkspace();
    Data outputs(2);
    compact.evaluateJvp(dual, {3, 2}, {2, -1}, outputs, changes);
    check(outputs == Data{6, 1} && changes == Data{1, 3}, "Compact JVP");

    const af::SecondOrder model(f);
    af::SecondOrderWorkspace scratch = model.createWorkspace();
    Data gradient(2), product(2);
    const double value = model.evaluate(scratch, {3, 2}, {1, 2}, gradient, product);
    check(value == 6 && gradient == Data{2, 3} && product == Data{2, 1}, "Second order");
    const af::CheckpointPlan blocks(f, 1);
    auto h = blocks.createHvpWorkspace();
    const auto price = blocks.evaluateHvp(h, {2, 5}, {1, -3}, gradient, product);
    check(price == 10 && gradient == Data{5, 2} && product == Data{-3, 1}, "Checkpoint HVP");
    auto first = blocks.createWorkspace();
    Data matrix(4);
    blocks.jacobian(first, {2,5}, outputs, matrix);
    check(outputs == Data{10,-3} && matrix == Data{5,2,1,-1}, "Checkpoint Jacobian");
    const af::SparseJacobian sparse(f);
    sparse.evaluate(first, {3,4}, outputs, matrix);
    check(outputs == Data{12,-1} && matrix == Data{4,3,1,-1}, "Checkpoint sparse");
    blocks.hessian(h, {2,5}, matrix);
    check(matrix == Data{0,1,1,0}, "Checkpoint Hessian");
}

// Exercise the same caller-owned buffers and failure contract on both targets.
template<class Evaluate>
void batches(Evaluate evaluate) {
    constexpr std::size_t rows = 9;
    Data inputs(2 * rows), values(2 * rows), gradients(2 * rows);
    for (std::size_t i = 0; i < inputs.size(); ++i) inputs[i] = static_cast<double>(i + 1);
    const af::BatchView batch{rows, {inputs.data(), inputs.size()}, {values.data(), values.size()}};
    const af::BufferView risk{gradients.data(), gradients.size()};
    auto invalid = batch;
    --invalid.values.size;
    rejects<std::invalid_argument>([&] { evaluate(invalid, risk); });
    check(values == Data(2 * rows) && gradients == Data(2 * rows), "Batch preflight");

    inputs[2] = std::numeric_limits<double>::infinity();
    rejects<std::domain_error>([&] { evaluate(batch, risk); });
    check(values[0] == 2 && values[1] == -1 && gradients[0] == 2 && gradients[1] == 1, "Valid prefix");
    for (std::size_t i = 2; i < values.size(); ++i)
        check(std::isnan(values[i]) && std::isnan(gradients[i]), "Invalid suffix");

    inputs[2] = 3;
    evaluate(batch, risk);
    for (std::size_t i = 0; i < inputs.size(); i += 2) {
        const double x = inputs[i], y = inputs[i + 1];
        check(values[i] == x * y && values[i + 1] == x - y &&
              gradients[i] == y && gradients[i + 1] == x, "Batch layout and recovery");
    }
}
} // namespace

int main() try {
    af::Tape tape;
    tape.reserveNodes(16);
    check(tape.nodeCount() == 0 && tape.nodeCapacity() >= 16, "Recording reservation");
    const af::Tape::Var x = tape.input();
    const af::Tape::Result legacy = tape.evaluate(x.exp(), {0.0});
    check(legacy.value == 1 && legacy.gradient == Data{1}, "Tape compatibility");

    const std::vector<std::uint8_t> bytes = af::serialize(record());
    const af::Function f = af::deserialize(bytes);
    std::vector<std::uint8_t> storage(af::serializedSize(f));
    const auto length = af::serializeInto(f, storage.data(), storage.size());
    check(length == bytes.size() && storage == bytes &&
          af::serialize(af::deserializeFrom(storage.data(), length)) == bytes, "Archive buffer");
    replay(f);
    auto w = f.createWorkspace();
    batches([&](af::BatchView batch, af::BufferView risk) { af::evaluateBatch(f, w, batch, risk); });

#if defined(EXPECT_ACCELERATION) && EXPECT_ACCELERATION
    const af::CheckpointPlan compact(f);
    af::ParallelEvaluator workers(compact, 2);
    batches([&](af::BatchView batch, af::BufferView risk) { workers.evaluate(batch, risk); });
    check(workers.workspaceBytes() == 2*compact.workspaceBytes(), "Parallel workspace size");
    af::ParallelSparseJacobian pool(af::SparseJacobian(f), compact, 2);
    Data pricesCsr(2), entries(4);
    pool.evaluate({3,4}, pricesCsr, entries);
    check(pricesCsr == Data{12,-1} && entries == Data{4,3,1,-1}, "Checkpoint sparse pool");
    af::AcceleratorCache cache(2);
    const af::Accelerator plan = cache.get(f);
    af::BatchWorkspace scratch = plan.createWorkspace();
    check(!plan.compiled() && plan.mathMode() == af::MathMode::standard, "Default execution mode");
    batches([&](af::BatchView batch, af::BufferView risk) { plan.evaluate(scratch, batch, risk); });

    const af::HvpAccelerator hvp = cache.getHvp(f, af::Backend::automatic, af::Compilation::jit);
    af::HvpWorkspace hw = hvp.createWorkspace();
    Data matrix(4);
    hvp.hessian(hw, {3, 2}, matrix);
    check(matrix == Data{0, 1, 1, 0}, "Dense Hessian");
    auto shared = hvp.firstOrder().createWorkspace();
    batches([&](af::BatchView batch, af::BufferView risk) {
        hvp.firstOrder().evaluate(shared, batch, risk);
    });
    auto directional = hvp.jvp().createWorkspace();
    Data prices(2), changes(2);
    hvp.jvp().evaluate(directional, {3, 2}, {1, 2}, 1, prices, changes);
    check(prices == Data{6, 1} && changes == Data{8, -1}, "Shared directional plan");
#endif
} catch (const std::exception& e) {
    std::cerr << "Consumer API contract failed: " << e.what() << '\n';
    return 1;
}
