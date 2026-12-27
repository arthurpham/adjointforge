# Installing AdjointForge

AdjointForge is a header-only C++17 library. The development version is 0.1.0.
Its API may change before release. CMake 3.16 or later can configure the project.
The `ctest --test-dir` command below requires CMake 3.20 or newer.

## Install a CMake package

Run the configure command for your target from the source directory. Use a fresh
build directory for each target.

| Target | Configure |
| --- | --- |
| Linux x86-64 | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DEXPECTED_BITS=64` |
| Windows x64 | `cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DEXPECTED_BITS=64` |
| Windows x86 | `cmake -S . -B build -G "Visual Studio 17 2022" -A Win32 -DEXPECTED_BITS=32` |

Build, test and install into a writable directory. Replace `<prefix>` with an
absolute directory path, such as `C:/libs/adjointforge` or `/opt/adjointforge`.

```sh
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix "<prefix>"
```

The prefix contains the public headers, CMake configuration and MIT license.
You can move the entire directory after installation. Keep the installation
subdirectories relative to the prefix. Configure with `-DBUILD_TESTING=OFF` to
skip the test targets and their thread dependency.

## Use the installed package

In your application's CMake project, link the exported interface target.
It provides the include path and the C++17 requirement.

```cmake
find_package(AdjointForge 0.1 CONFIG REQUIRED)
add_executable(pricer main.cpp)
target_link_libraries(pricer PRIVATE AdjointForge::AdjointForge)
```

Pass `"-DCMAKE_PREFIX_PATH=<prefix>"` to CMake when configuring the application.
The version file accepts compatible patch releases within the requested minor
version. To pin an exact version, use `find_package(AdjointForge 0.1.0 EXACT CONFIG REQUIRED)`.

For a complete example, build the [pricing library and consumer](../tests/consumer)
from the AdjointForge source directory. On Windows, pass the same generator
and architecture options as in the table above.

```sh
cmake -S tests/consumer -B consumer-build "-DCMAKE_PREFIX_PATH=<prefix>" -DCMAKE_BUILD_TYPE=Release
cmake --build consumer-build --config Release
ctest --test-dir consumer-build -C Release --output-on-failure
```

## Embed the source

If the source is in `third_party/adjointforge`, use the following in your
application's CMake project.

```cmake
add_subdirectory(third_party/adjointforge)
target_link_libraries(pricer PRIVATE AdjointForge::AdjointForge)
```

The source tree also provides the original `adjointforge` target. Embedding it
adds no tests or installation rules to the parent project.

For a build without CMake, add the source tree's `include` directory to the
compiler's include path and enable C++17. Include the same header in all cases.

```cpp
#include <adjointforge/adjointforge.hpp>
```

## Keep the public API independent

The consumer builds a static pricing library. Its [public header](../tests/consumer/include/pricing.hpp)
uses only ordinary doubles and a result struct. The pricing library links the
installed package privately. The executable only links the pricing library.
[One implementation](../tests/consumer/model.cpp) works with doubles and
recorded scalars. [The risk calculation](../tests/consumer/risk.cpp) uses a
read-only function and a thread-local workspace for repeated synchronous calls.
Use separate workspaces for concurrent or reentrant calls, including nested
requests on the same thread. A pool can bound memory when there are many threads.
