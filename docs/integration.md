# Pilot AdjointForge in a C++ library

Start with a fixed set of payments or one vanilla option. Keep the existing
calculation available so you can compare results on the same market snapshot
and turn off the integration without changing callers.

## Verify the build

Pin a source revision, rebuild the consumer with its matching headers
and retain the [binary build record](package-compatibility.md).
Test a relocated installation in a separate build directory. Check
the compiler runtime and configuration before using the package in a
host that loads several libraries into the same process.

## Keep the pricing boundary small

1. Link [the package](installation.md) privately. Keep the public inputs and
   results in existing host types. Avoid passing recorder handles, workspaces
   or STL containers across a DLL boundary between different C++ runtimes.
   The [shared library example](../tests/consumer/shared/README.md) tests
   this boundary with opaque sessions and caller-owned buffers.
2. Template only the numerical part of the model. Use `T{}` for a zero
   accumulator and unqualified math calls with `using std::exp;`. Keep dates,
   calendars, indices, ownership and data loading outside the recording.
   Wrap an existing routine with [custom derivative callbacks](custom.md)
   when it already exposes the needed local sensitivities. Reuse an existing
   multi-output recording with [`Recorder::call`](composition.md).
3. Identify which parameters should change without recording again. Declare
   them with separate `input()` calls in a fixed order. Prefer named fields or
   an enum to positional indices in application code. A recorded double
   literal stays fixed for the lifetime of the function.
4. Save the finalized function alongside its input mapping. Share it read-only
   across requests. Cache by model version, schedule, dimensions and all
   embedded constants. Rebuild when any of these change. Avoid caching graphs
   by trade ID alone. [Application-owned buffers](serialization.md#application-owned-buffers)
   support direct archive reads and writes. Keep [custom IDs](registry.md)
   and model parameters versioned together.
5. Allocate a workspace once per worker. Give nested calls a different
   workspace. A copied function accepts the original workspace. A re-recorded
   or optimized function needs its own. Use `f.accepts(w)` for a compatibility
   check when changing cached models.
6. Apply business-domain checks on each scenario before evaluation. For
   example, the [option model](../examples/option_model.hpp) requires strictly
   positive expiry and volatility. Convert errors to the host's normal
   error-reporting mechanism and discard invalid results.

The [standalone consumer](../tests/consumer) demonstrates a private pricing
library and a separate application. Its two-year maturity is a fixed constant.
Treat maturity as an input if it changes from one scenario to the next.

## Choose a derivative operation

Use a prepared function for one point or a prepared batch plan for many
scenarios. For operations on `w`, set inputs and call `f.forward(w)` first.

| Requested result | Operation |
| --- | --- |
| Prices alone | Read `w.value(i)` |
| One output against every input | `f.reverse(w, i)` |
| Sensitivities of a weighted portfolio | `f.reverse(w, weights)` |
| Effect of one input shock on every output | [`f.jvp(w, direction, result)`](jvp.md) |
| Full matrix for calibration | [`f.jacobian(w, matrix)`](jacobian.md) |
| Many scenarios with one gradient per row | [`evaluateBatch`](batch.md) handles forward internally |

Derivatives follow the units of the recorded inputs. If annual rates are
decimals, multiply a rate derivative by 0.0001 for the linear impact of
one basis point. Compare this estimate with full repricing before using it
for larger shocks.

## Reuse plans for bulk risk

For the optional compiled component, keep one
[bounded cache](cache.md) per service or model group. Prepare plans when a
model is loaded, then store the handles with the model. The same
`HvpAccelerator` can serve both batch products and single-point Hessians.

| Requested result | Prepared plan and operation |
| --- | --- |
| Values and gradients across scenarios | `cache.get(f, backend, mode)` and `evaluate` |
| All prices and their changes along one shock per scenario | `cache.getJvp(f, backend, mode)` and [batch evaluation](jvp.md#batch-evaluation-with-simd-and-jit) |
| Value, gradient and curvature along one shock per scenario | `cache.getHvp(f, backend, mode)` and [`evaluate`](hvp.md) |
| All three batch operations | One `getHvp` result with [`firstOrder()` and `jvp()`](hvp.md#reuse-the-compiled-sweeps) |
| Full Hessian at one input point | The same second-order plan and [`hessian`](hvp.md#dense-hessian-at-a-single-point) |
| Many independent second-order scenarios on spare cores | A [`ParallelHvpEvaluator`](parallel.md#second-order-scenarios) with the second-order plan |
| Gradients or Hessian-vector products on long graphs | [`CheckpointPlan`](checkpoint.md) with `evaluateBatch`, `evaluateBatchVjp` or `evaluateBatchHvp` |
| Sparse matrices on long graphs | [SparseJacobian](sparse.md#long-graphs) with a checkpoint workspace or a [parallel sparse pool](parallel.md#sparse-jacobians-at-one-point) |
| Dense matrices on long graphs | [`CheckpointPlan::jacobian` or `hessian`](checkpoint.md#dense-matrices) |
| Values and directional derivatives with limited scratch | A [`ValuePlan`](compact.md), also available through `CheckpointPlan::valuePlan()` |

For an input move `d`, the product is the vector `H d`. The quadratic
price adjustment is half the dot product of `d` with that vector. Use the
same units for the move and the model inputs. The
[portfolio example](../examples/portfolio) keeps these operations behind
a pricing interface that accepts ordinary doubles.

## Acceptance checks for the host

- Run both implementations on representative and stressed inputs, including
  negative rates, close-to-expiry trades and scenarios near payoff boundaries.
  Set separate absolute and relative tolerances for values and each risk unit.
- Compare smooth derivatives with closed-form references and centered bumps
  at several step sizes. The [callback check](custom.md#check-a-rule-before-integration)
  compares both gradient and Hessian entries with differences of values.
  Keep random numbers fixed between valuations in a
  Monte Carlo model. A pathwise derivative alone can miss boundary effects
  for discontinuous payoffs. Review [branch conventions](selection.md) before
  relying on sensitivities at a kink.
- Exercise the actual production compiler flags, thread pool, cache eviction,
  invalid inputs and fallback path. Keep IEEE floating-point checks enabled.
  Verify that large graphs fit the smallest deployment's address space.
  The [large projection example](large_graph.md) shows how to budget
  for the recording, plans and workspaces separately.
- Measure cold recording, warm valuation, gradients, peak process memory and
  tail latency separately on the deployment hardware. Compare with the
  existing implementation. The [included benchmark](../benchmarks/README.md)
  is a starting point for measurement.
- Run in parallel with the established implementation on a sample of requests.
  Investigate differences before switching downstream consumers. Retain the
  ability to revert to the old calculation.

The engine supports first and [second derivatives](second_order.md) and
optional [SIMD batch execution](acceleration.md). For an existing compiled
routine or solver, supply [local derivatives](custom.md) or record the
numerical path that needs differentiation. Validate this boundary
separately before enabling it in production.
