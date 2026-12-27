#include "jit_memory.hpp"
#include <algorithm>
#include <iostream>
#include <type_traits>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <string>
#endif

namespace {
using adjointforge::detail::CodeMemory;
static_assert(!std::is_copy_constructible_v<CodeMemory>);
static_assert(!std::is_copy_assignable_v<CodeMemory>);

enum class Mapping { rx, absent, unexpected };

Mapping mapping(std::uintptr_t address, std::size_t length) {
#if defined(_WIN32)
    MEMORY_BASIC_INFORMATION info{};
    if (!VirtualQuery(reinterpret_cast<const void*>(address), &info, sizeof(info)))
        return Mapping::unexpected;
    if (info.State == MEM_FREE) return Mapping::absent;
    if (info.State == MEM_COMMIT && info.Type == MEM_PRIVATE && info.RegionSize >= length &&
        info.AllocationProtect == PAGE_READWRITE && info.Protect == PAGE_EXECUTE_READ)
        return Mapping::rx;
#elif defined(__linux__)
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        std::uintptr_t low, high;
        char flags[5];
        if (std::sscanf(line.c_str(), "%" SCNxPTR "-%" SCNxPTR " %4s", &low, &high, flags) != 3)
            return Mapping::unexpected;
        if (address < low || address >= high) continue;
        if (high - address >= length && std::string(flags) == "r-xp") return Mapping::rx;
        return Mapping::unexpected;
    }
    if (maps.eof()) return Mapping::absent;
#else
    (void)address;
    (void)length;
#endif
    return Mapping::unexpected;
}
} // namespace

int main() {
    constexpr std::size_t limit = 16u * 1024u * 1024u;
    std::vector<std::uint8_t> bytes(limit + 1);
    if (CodeMemory(std::vector<std::uint8_t>{}).data() || CodeMemory(bytes).data()) {
        std::cerr << "Invalid code size accepted\n";
        return 1;
    }

    // Inspect the entire allocation. Never execute the test data or try to
    // write through an executable pointer.
    bytes.resize(limit);
    bytes.front() = 1;
    bytes.back() = 2;
    std::uintptr_t address;
    {
        CodeMemory memory(bytes);
        if (!memory.data()) {
            std::cerr << "Executable mappings unavailable on this host\n";
            return 77;
        }
        address = reinterpret_cast<std::uintptr_t>(memory.data());
        if (mapping(address, bytes.size()) != Mapping::rx ||
            !std::equal(bytes.begin(), bytes.end(), memory.data())) {
            std::cerr << "Expected an intact private read/execute mapping\n";
            return 1;
        }
    }
    if (mapping(address, bytes.size()) != Mapping::absent) {
        std::cerr << "Code mapping still present after destruction\n";
        return 1;
    }
}
