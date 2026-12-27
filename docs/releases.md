# Downloads and releases

## Install a verified build

Choose a [published version](https://github.com/arthurpham/adjointforge/releases)
or download `AdjointForge-bundle-<commit>` from a successful
[main workflow run](https://github.com/arthurpham/adjointforge/actions/workflows/test.yml?query=branch%3Amain).
GitHub requires sign-in for workflow artifacts and keeps the bundle for
14 days. Unpack the outer artifact once. It contains four CPack ZIPs and
`SHA256SUMS`. For a published version, download the checksum file and the
desired ZIP directly from the release.

Each filename starts with `AdjointForge-<version>`. Development builds add
`-dev.<first 12 commit digits>` before the suffix. The full commit ID is
available as `AdjointForge_SOURCE_REVISION` after package discovery.

| Suffix | Contents |
| --- | --- |
| `-headers.zip` | Portable C++17 core, CMake files and license |
| `-Windows-32bit-MSVC-jit.zip` | Core and Win32 static library built with Visual Studio 2022 and /MD |
| `-Windows-64bit-MSVC-jit.zip` | Core and x64 static library built with Visual Studio 2022 and /MD |
| `-Linux-64bit-GNU-jit.zip` | Core and x86-64 static library built with GCC on Ubuntu 24.04 |

The binary packages include SIMD dispatch and JIT support. Check
[toolchain compatibility](package-compatibility.md) before linking.

### Verify downloads

Run these commands in the directory containing the ZIPs and `SHA256SUMS`.
On Linux, use the following for the entire bundle.

```sh
sha256sum --strict --check SHA256SUMS
```

For a single archive, use `sha256sum --check --ignore-missing SHA256SUMS`
and confirm that your chosen file appears with `OK`. On Windows, run
PowerShell and supply the downloaded ZIP's filename when prompted.

```powershell
$name = Read-Host "ZIP filename"
$lines = @(Get-Content -LiteralPath SHA256SUMS | Where-Object { $_.EndsWith("  $name") })
if ($lines.Count -ne 1) { throw "Expected one checksum for $name" }
$hash = (Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash
if ($hash -ne $lines[0].Substring(0, 64)) { throw "Checksum mismatch for $name" }
```

A checksum detects changed bytes. Obtain the checksum list from the
trusted release or workflow run. Extract the chosen ZIP into a fresh
directory and set `CMAKE_PREFIX_PATH` to the root containing `include`,
`lib` and `share`. Follow the [CMake examples](installation.md).

## Maintainer workflow

1. Set the intended three-part project version in `CMakeLists.txt` and
   review version references in documentation and consumer fixtures.
   Merge the change and check the successful run for that commit.
2. When ready to publish, create and push a new lightweight or annotated
   tag named `v<major>.<minor>.<patch>` at the selected commit. For
   example, version `0.1.0` requires exactly `v0.1.0`. Restrict creation and
   modification of `v*` tags to release maintainers in repository rules.
3. Monitor the tag run. Its jobs rebuild the four packages with versioned
   names, run CTest, benchmarks, compiler sanitizer checks and installed
   consumers, then verify every package before publication.

Branches, pull requests and manual runs exercise assembly without publishing.
The assembly job checks archive names and roots, revisions, header and
license contents, platform metadata and static library hashes. It computes
checksums over the original ZIPs tested by consumers. CI also builds a
versioned header package and tests the publication commands with a local
stand-in for the GitHub CLI.

Only the publish job has write access. It runs on a new version tag in
`arthurpham/adjointforge` after assembly succeeds. It checks that the
remote tag still identifies the tested commit, checks for an existing
release or draft, creates a draft with generated notes, downloads all five
assets again and compares them byte for byte. It checks the tag again
before making the draft public. No checkout or rebuild runs in that job.

### Recover from a failed run

If assembly fails, no draft is created. Inspect the first failing job.
Retry transient failures in the original run. If a draft exists after an
upload or verification failure, inspect it and the logs before retrying.
The workflow refuses to replace an existing release or draft. Remove an
incomplete draft only after confirming that it is safe to discard. Keep
published tags fixed and use a new version for corrections.
