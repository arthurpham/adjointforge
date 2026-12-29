#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace benchmark {
inline std::uint64_t peakBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return counters.PeakWorkingSetSize;
#elif defined(__linux__)
    // Reading the current executable's peak avoids inheriting a large
    // resident set from the parent process at fork.
    std::ifstream status("/proc/self/status");
    std::string field;
    std::uint64_t kib = 0;
    while (status >> field) {
        if (field == "VmHWM:" && status >> kib) return kib*1024;
        std::getline(status, field);
    }
#endif
    return 0;
}
} // namespace benchmark
