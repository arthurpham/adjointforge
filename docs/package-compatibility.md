# Checking an installed package

Use the [installation guide](installation.md) to build or relocate the package.
A header-only installation works across architectures. A package that includes
`AdjointForge::Acceleration` contains a static C++ library for one target.
For a project that embeds only the core on another target, install the
header-only package separately.

## Choosing a binary

Configure the consumer with its actual target toolchain and pass the
installation prefix to CMake. Check the metadata after package discovery.

```cmake
find_package(AdjointForge 0.1 CONFIG REQUIRED COMPONENTS Acceleration)
message(STATUS "AdjointForge target ${AdjointForge_TARGET_SYSTEM} ${AdjointForge_TARGET_ARCHITECTURE} ${AdjointForge_TARGET_BITS}-bit")
message(STATUS "Built with ${AdjointForge_BUILD_COMPILER_ID} ${AdjointForge_BUILD_COMPILER_VERSION}")
message(STATUS "SIMD kernels ${AdjointForge_SIMD_BACKENDS}, JIT ${AdjointForge_JIT_FOUND}")
```

| Variable | Meaning |
| --- | --- |
| `AdjointForge_SOURCE_REVISION` | Full source commit ID if supplied by the builder |
| `AdjointForge_BUILD_COMPILER_ID` | CMake C++ compiler ID at package configuration |
| `AdjointForge_BUILD_COMPILER_VERSION` | C++ compiler version reported by CMake |
| `AdjointForge_TARGET_SYSTEM` | Target operating system from CMake |
| `AdjointForge_TARGET_BITS` | Pointer width in bits |
| `AdjointForge_TARGET_ARCHITECTURE` | Recognized target CPU, one of `x86`, `x64`, `arm` or `arm64` |
| `AdjointForge_SIMD_BACKENDS` | CMake list of built kernels from `SSE2`, `AVX2` and `AVX512` |
| `AdjointForge_Acceleration_FOUND` | The package includes the acceleration component |
| `AdjointForge_JIT_FOUND` | The package includes the supported native compiler component |

Header-only packages report empty target and SIMD fields. A compiled package
can report an empty architecture if CMake supplies no recognized target.
The kernel list describes the binary. Use `isAvailable` and the prepared
plan's `backend()` and `compiled()` to inspect runtime behavior.

## What CMake checks

A compiled package rejects a known difference in target operating system,
pointer width or recognized CPU architecture before importing library targets.
For instance, an ARM64 and an x64 build have the same pointer width but use
different instructions. The package checks the Visual Studio platform,
compiler architecture ID or compiler target triple in that order. On Linux
it can also use the target system processor. Set the target processor and
compiler target correctly in a cross-compilation toolchain file.

An unknown architecture skips that comparison. CMake's package version
check can also reject a pointer-width mismatch before the config file runs.
The compiler ID and version are informational. Confirm C++ runtime, standard
library ABI, build configuration and compiler compatibility for the host
application. Use a matching source build if uncertain. A successful configure
does not guarantee ABI compatibility.

## Identify a build

The release jobs embed the commit checked out by GitHub Actions. A pull
request build normally uses a test merge commit. Prefer the successful
`main` build for a merged revision. For your own packages, pass
`-DADJOINTFORGE_SOURCE_REVISION=<full Git commit ID>` at configure time.
This value is optional. Leave it empty for a modified working tree.

A compiled installation includes a text file for the selected configuration
under `share/AdjointForge`, for example `build-Release.txt`. It records the
revision, compiler, target, MSVC runtime selection, JIT setting, archive name
and SHA-256 digest of the installed library. The digest covers the static
library only. Compare the digest against a trusted CI log or build record
when moving a binary between systems. The manifest itself is unsigned.

```sh
cmake -E sha256sum lib/libadjointforge_acceleration.a
```

With a Visual Studio installation use
`cmake -E sha256sum lib/adjointforge_acceleration.lib`. Install different
configurations into distinct prefixes to avoid overwriting the archive.
Rebuild all consumers after changing the installed headers or library.

## Test a relocated installation

From the repository root, pass the path to one extracted compiled package.

```sh
cmake "-DADJOINTFORGE_PREFIX=<absolute installation prefix>" -P tests/package_compatibility.cmake
```

The script simulates mismatched consumer targets without a compiler. It
includes the relocated config directly to test its guards independently
of CMake's package version check. Pair this with the [installed consumer](../tests/consumer)
built and executed with the intended compiler and target.
