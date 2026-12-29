#include "cost.hpp"
#include <adjointforge/custom.hpp>
#ifdef COST_ACCELERATION
#include <adjointforge/hvp.hpp>
#else
#include <adjointforge/checkpoint.hpp>
#endif
#include <cmath>
#include <new>
#include <stdexcept>

namespace af = adjointforge;
namespace {
af::Function model(double k) {
    // Capture the configuration by value. The completed model retains
    // the callbacks after this factory and the recorder have gone away.
    const af::CustomUnary surcharge(
        [k](double vol) {
            if (vol < 0) throw std::domain_error("Negative volatility");
            return k*vol*vol;
        },
        [k](double vol) { return 2*k*vol; },
        [k](double) { return 2*k; });
    af::Recorder r;
    const auto amount = r.input(), volatility = r.input();
    return r.finalizeAndReset(amount * (1.0 + surcharge(volatility)));
}

template<class Action>
CostStatus translate(Action action) noexcept {
    try {
        action();
        return CostStatus::ok;
    } catch (const std::invalid_argument&) {
        return CostStatus::invalid;
    } catch (const std::length_error&) {
        return CostStatus::invalid;
    } catch (const std::domain_error&) {
        return CostStatus::numerical;
    } catch (const std::overflow_error&) {
        return CostStatus::numerical;
    } catch (const std::bad_alloc&) {
        return CostStatus::allocation;
    } catch (...) {
        return CostStatus::failure;
    }
}
} // namespace

struct CostSession {
#ifdef COST_ACCELERATION
    af::HvpAccelerator plan;
    af::HvpWorkspace workspace;
    explicit CostSession(double k)
        : plan(model(k), af::Backend::automatic, af::Compilation::jit), workspace(plan.createWorkspace()) {}
#else
    af::CheckpointPlan plan;
    af::CheckpointHvpWorkspace workspace;
    explicit CostSession(double k) : plan(model(k)), workspace(plan.createHvpWorkspace()) {}
#endif
};

CostStatus cost_create(double coefficient, CostSession** result) noexcept {
    if (!result) return CostStatus::invalid;
    *result = nullptr;
    if (!std::isfinite(coefficient) || coefficient <= 0) return CostStatus::invalid;
    return translate([&] { *result = new CostSession(coefficient); });
}

void cost_destroy(CostSession* session) noexcept { delete session; }

int cost_uses_jit(const CostSession* session) noexcept {
#ifdef COST_ACCELERATION
    return session && session->plan.compiledHvp();
#else
    (void)session;
    return 0;
#endif
}

CostStatus cost_batch(CostSession* session, std::size_t rows, CostInput inputs, CostInput directions,
                      CostOutput values, CostOutput gradients, CostOutput products) noexcept {
    if (!session) return CostStatus::invalid;
    return translate([&] {
        const af::BatchView request{rows, {inputs.data, inputs.count}, {values.data, values.count}};
        const af::ConstBufferView d{directions.data, directions.count};
        const af::BufferView g{gradients.data, gradients.count}, h{products.data, products.count};
#ifdef COST_ACCELERATION
        session->plan.evaluate(session->workspace, request, d, g, h);
#else
        session->plan.evaluateBatchHvp(session->workspace, request, d, g, h);
#endif
    });
}
