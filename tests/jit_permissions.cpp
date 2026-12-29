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

enum class Mapping { building, rx, reserved, absent, unexpected };

Mapping mapping(std::uintptr_t address, std::size_t length) {
#if defined(_WIN32)
    MEMORY_BASIC_INFORMATION info{};
    if (!VirtualQuery(reinterpret_cast<const void*>(address), &info, sizeof(info)))
        return Mapping::unexpected;
    if (info.State == MEM_FREE) return Mapping::absent;
    if (info.State == MEM_RESERVE) return Mapping::reserved;
    if (info.State == MEM_COMMIT && info.Type == MEM_PRIVATE && info.RegionSize >= length &&
        info.Protect == PAGE_READWRITE)
        return Mapping::building;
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
        if (high - address >= length && std::string(flags) == "-w-p") return Mapping::building;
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
    constexpr auto limit = CodeMemory::limit;
    // Never call the test data or try to write through an executable pointer.
    std::uintptr_t address;
    {
        CodeMemory memory;
        if (memory.data() || memory.writable() || memory.publish(1) ||
            memory.grow(0) || memory.grow(limit+1) || memory.grow(1, limit+1)) {
            std::cerr << "Invalid code size accepted\n";
            return 1;
        }
        auto* p = memory.grow(9, 262144);
        if (!p) return 77;
        address = reinterpret_cast<std::uintptr_t>(p);
        if (memory.data() || memory.publish(0) || memory.publish(memory.writable()+1) ||
            memory.writable() < 9 || mapping(address, memory.writable()) != Mapping::building)
            return 1;
        p[0] = 1;
        p[8] = 2; // Simulate a discarded final prologue.
        if (!memory.publish(1)) return 77;
        if (memory.writable() || memory.grow(1) || memory.publish(1) ||
            memory.data() != p || memory.data()[0] != 1 || memory.data()[8] != 0 ||
            mapping(address, 1) != Mapping::rx)
            return 1;
        const auto tail = mapping(address+131072, 1);
        if (tail != Mapping::absent && tail != Mapping::reserved) {
            std::cerr << "Excess pages retained\n";
            return 1;
        }
    }
    if (mapping(address, 1) != Mapping::absent) return 1;

    // Cross both commit and reservation boundaries. Every growth must
    // preserve previous data and return an exclusively writable image.
    {
        CodeMemory memory;
        std::size_t previous = 0;
        for (auto requested : {std::size_t{19}, std::size_t{66000}, std::size_t{900000}, limit}) {
            auto* p = memory.grow(requested);
            if (!p || memory.writable() < requested || memory.writable() > limit || memory.data())
                return 1;
            address = reinterpret_cast<std::uintptr_t>(p);
            if (mapping(address, requested) != Mapping::building) return 1;
            for (std::size_t i = 0; i < previous; ++i)
                if (p[i] != static_cast<std::uint8_t>(i+1)) return 1;
            for (std::size_t i = previous; i < requested; ++i) p[i] = static_cast<std::uint8_t>(i+1);
            previous = requested;
        }
        if (memory.grow(limit+1) || !memory.publish(limit) || !memory.data() ||
            mapping(address, limit) != Mapping::rx) {
            std::cerr << "Expected an intact private read/execute mapping\n";
            return 1;
        }
        for (std::size_t i = 0; i < limit; ++i)
            if (memory.data()[i] != static_cast<std::uint8_t>(i+1)) return 1;
    }
    if (mapping(address, limit) != Mapping::absent) {
        std::cerr << "Code mapping still present after destruction\n";
        return 1;
    }
}
