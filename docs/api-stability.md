# API stability and compatibility

AdjointForge is pre-1.0. **Pin a tested commit or archive checksum** for
development builds. Multiple snapshots can report the same CMake version,
even with `EXACT`. Use `AdjointForge_SOURCE_REVISION` when the packager
supplies it. See [downloads and releases](releases.md).

## Source compatibility

For published releases, compatibility means an existing documented C++17
call can be rebuilt and retains its documented behavior. The policy covers
the following interfaces.

| Interface | Expectations before 1.0 |
| --- | --- |
| Core | Preserve documented header-only calls and the `AdjointForge::AdjointForge` target across patch releases in a minor line. This includes `Recorder`, `Scalar`, `Function`, `Workspace`, batch views and the original `Tape::Var` and `Tape::evaluate` interface. |
| Preview | The optional `AdjointForge::Acceleration` component includes compiled plans, worker pools, tuning and vector math. Its C++ API can change even in a pre-1.0 patch. Pin the build and retest these calls on each upgrade. |
| Internal | `adjointforge::detail`, private headers and implementation files can change at any time. Include the documented public header for each feature. |

Before 1.0, use a minor version bump for breaking core changes. Document
breaking changes, including preview changes, and migration steps in the
release notes. At 1.0, identify the stable interfaces explicitly. For those
interfaces, reserve breaking changes for major releases and announce
deprecations with a replacement before removal.

## Package selection and binaries

The installed CMake version file uses `SameMinorVersion`.
`find_package(AdjointForge 0.1.0 CONFIG REQUIRED)` accepts 0.1.0 or a later
0.1 patch and rejects 0.2.0. Request `COMPONENTS Acceleration` when linking
the extension. The `JIT` component describes build support. Runtime fallback
can still occur.

There is no cross-version C++ ABI guarantee. Rebuild consumers after each
upgrade, using headers and static libraries from the same package. Match
the target, compiler ABI, standard library and runtime configuration.
[Package checks](package-compatibility.md) catch some target mismatches.

## Behavior and saved models

- Rely on documented exception categories, result validity and buffer order.
  For example, a wrong seed count throws `std::invalid_argument`. Forward
  values remain available, and reading a stale gradient throws
  `std::logic_error`. See the [numerical contract](../README.md#numerical-contract)
  for domain, overflow and index errors.
  [Batch shape errors](batch.md#validation-and-failures)
  leave destinations untouched. Numerical row failures preserve completed
  rows and invalidate the remaining suffix with NaNs. Exception text,
  performance and bitwise agreement across backends can change.
- The [graph archive](serialization.md) has its own format version. Plain
  archives use version 1. [Registered custom calls](registry.md) use version
  2. Preserve existing tag meanings and bump the format version for
  incompatible encodings. An older reader rejects unknown versions or
  operations with `std::invalid_argument`. Keep the model schema and source
  alongside saved graphs. Recreate workspaces and plans after loading.

## Upgrade checks

The [installed consumer](installation.md#use-the-installed-package) builds
each public header in a separate C++17 translation unit. Its [API
test](../tests/consumer/api_contract.cpp) exercises legacy and current
calls against the installed package, including recovery after invalid
inputs. The [version checks](../tests/consumer/version.cmake) exercise
the installed CMake version file. The library's [serialization
tests](../tests/serialization.cpp) and [registry tests](../tests/registry.cpp)
retain independent version 1 and 2 byte fixtures to detect incompatible
format changes.

On upgrade, rebuild this consumer and your application. Check the models
you have saved and the numerical tolerances you require on every deployment
target. In particular, retest opt-in SIMD math at the tails of distributions.
