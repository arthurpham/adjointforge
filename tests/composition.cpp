#include "custom_model.hpp"
#include <adjointforge/checkpoint.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/registry.hpp>
#include <adjointforge/sparse.hpp>
#include <future>
#include <memory>

namespace {
using namespace custom_test;
using Args = std::vector<af::Scalar>;

void branches() {
    af::Recorder inner;
    const auto x = inner.input();
    const auto square = x*x;
    const auto y = inner.input(), exponent = inner.input();
    const auto cost = af::select(x < y, af::fma(x, y, square), x-y);
    (void)inner.input();
    const auto block = af::deserialize(af::serialize(inner.finalize(
        {cost, x, y, -0.0, cost, af::log(x), af::pow(x, exponent)})));

    af::Recorder r;
    const auto a = r.input(), b = r.input();
    const Args args{a+b, b, 2.0, a};
    const auto outputs = r.call(block, args);
    check(outputs.size() == 7, "Wrong call arity");
    // Discard the log. A passive exponent makes the negative base valid.
    const auto f = r.finalize({outputs[0], outputs[1], outputs[3], outputs[4], outputs[6]});
    for (const auto& model : {f, af::optimize(f)}) {
        check(model.inputCount() == 2 && model.outputCount() == 5, "Incorrect model shape");
        const af::CheckpointPlan plan(model, 2);
        auto w = plan.createHvpWorkspace();
        Data g(2), hv(2);
        check(plan.evaluateHvp(w, {-3,1}, {2,-1}, g, hv) == 2 &&
              g == Data{-3,-5} && hv == Data{1,2}, "Fused selected branch");
        check(plan.evaluateHvp(w, {2,1}, {2,-1}, g, hv) == 2 &&
              g == Data{1,0} && hv == Data{0,0}, "Linear selected branch");
        auto work = model.createWorkspace();
        work.setInputs({-3,1});
        model.forward(work);
        check(work.value(1) == -2 && std::signbit(work.value(2)) && work.value(3) == 2 &&
              work.value(4) == 4, "Call aliases and literals");
        model.reverse(work, {1,0,0,-1,1});
        check(work.gradient(0) == -4 && work.gradient(1) == -4, "Repeated outputs");
    }
}

void nested() {
    const auto q = quadratic();
    af::CustomRegistry reg;
    reg.bind(99, q);
    const auto block = [&] {
        af::Recorder r;
        const auto x = r.input(), y = r.input();
        return reg.deserialize(reg.serialize(r.finalize(q(x,y))));
    }();
    const auto model = [&] {
        af::Recorder r;
        const auto x = r.input();
        const auto a = r.call(block, {x,x})[0];
        const auto b = r.call(block, {a,2.0})[0];
        // Compose a snapshot with the same recorder after a later input.
        const auto before = r.finalize(b);
        const auto y = r.input();
        auto c = r.call(before, {y});
        check(before.nodeCount() == 4 && before.inputCount() == 1, "Changed snapshot");
        return r.finalize({b, c[0]});
    }();
    check(model.customFunctionCount() == 1 && model.nodeCount() == 8, "Rule reuse");
    const auto copy = reg.deserialize(reg.serialize(model));
    const af::CheckpointPlan plan(copy, 1);
    auto h = plan.createHvpWorkspace();
    Data g(2), product(2);
    // q(q(x,x),2) = 64*x^4 + 48*x^2 + 16.
    check(plan.evaluateHvp(h, {1,-1}, {-2,3}, g, product) == 128 &&
          g == Data{352,0} && product == Data{-1728,0}, "Nested Hessian");
    const af::SparseJacobian sparse(copy);
    auto w = sparse.createWorkspace();
    Data values(2), entries(sparse.nonzeros());
    sparse.evaluate(w, {1,-1}, values, entries);
    check(sparse.columnIndices() == std::vector<Index>{0,1} &&
          entries == Data{352,-352} && values == Data{128,128}, "Nested sparse derivatives");
}

void ownership() {
    std::weak_ptr<const double> capture;
    const auto f = [&] {
        af::Recorder r;
        const auto y = r.input();
        const auto saved = [&] {
            auto value = std::make_shared<const double>(3.0);
            capture = value;
            const af::CustomUnary offset([value](double x) { return x + *value; },
                                         [](double) { return 1.0; });
            const af::CustomUnary unused(
                [](double) -> double { throw std::runtime_error("Premature replay"); },
                [](double) { return 1.0; });
            af::Recorder inner;
            const auto x = inner.input();
            return r.call(inner.finalize({offset(x), unused(x)}), {2.0});
        }();
        check(!capture.expired(), "Lost imported rule");
        return r.finalize(saved[0] + y);
    }();
    check(!capture.expired() && f.customFunctionCount() == 1, "Pruned the wrong callback");
    auto w = f.createWorkspace();
    w.setInputs({7});
    f.forward(w);
    f.reverse(w);
    check(w.value() == 12 && w.gradient(0) == 1, "Passive call");
}

void validation() {
    af::Recorder other, r;
    const auto x = other.input(), y = r.input();
    const auto f = other.finalize({x, x});
    rejects<std::invalid_argument>([&] { (void)r.call(f, {}); });
    rejects<std::invalid_argument>([&] { (void)r.call(f, {y, 1}); });
    rejects<std::invalid_argument>([&] { (void)r.call(f, {x}); });
    check(r.nodeCount() == 1, "Invalid call mutated recording");
    const auto aliases = r.call(f, {y});
    check(r.nodeCount() == 1 && aliases.size() == 2, "Identity call added operations");
    const auto unused = other.finalize({-0.0, 3.0});
    rejects<std::invalid_argument>([&] { (void)r.call(unused, {}); });
    const auto constants = r.call(af::Recorder{}.finalize({-0.0, 3.0}), {});
    const auto out = r.finalize({aliases[0]+aliases[1], constants[0], constants[1]});
    auto w = out.createWorkspace();
    w.setInputs({4});
    out.forward(w);
    check(w.value() == 8 && std::signbit(w.value(1)) && w.value(2) == 3, "Input-free call");
}

void parallelRecording() {
    af::Recorder source;
    const auto x = source.input();
    auto acc = source.input();
    for (int i = 0; i < 256; ++i) acc += x;
    const auto block = source.finalize(acc);
    const auto repeat = [&] {
        af::Recorder r;
        const auto a = r.input();
        auto y = a;
        for (int i = 0; i < 257; ++i) y = r.call(block, {a,y})[0];
        check(r.nodeCount() == 65793, "Long composition");
        const auto result = r.evaluate(y, {2});
        check(result.value == 2*65793 && result.gradient[0] == 65793, "Deep derivative");
    };
    auto second = std::async(std::launch::async, repeat);
    repeat();
    second.get();
}
} // namespace

int main() {
    branches();
    nested();
    ownership();
    validation();
    parallelRecording();
}
