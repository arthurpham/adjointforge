#include <cstring>
#include <iostream>
#include <string>
#include <thread>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64EC)
#include <intrin.h>
#elif (defined(__i386__) || defined(__x86_64__)) && !defined(_M_ARM64EC)
#include <cpuid.h>
#endif

namespace {
// Read only the public processor brand. Never record the machine name,
// timestamps, environment variables or any machine-specific identifiers.
std::string cpuBrand() {
    char brand[49]{};
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64EC)
    int data[4];
    __cpuid(data, static_cast<int>(0x80000000u));
    if (static_cast<unsigned>(data[0]) < 0x80000004u) return "unknown";
    for (unsigned i = 0; i < 3; ++i) {
        __cpuid(data, static_cast<int>(0x80000002u + i));
        std::memcpy(brand + 16*i, data, 16);
    }
#elif (defined(__i386__) || defined(__x86_64__)) && !defined(_M_ARM64EC)
    if (__get_cpuid_max(0x80000000u, nullptr) < 0x80000004u) return "unknown";
    for (unsigned i = 0; i < 3; ++i) {
        unsigned data[4];
        __cpuid(0x80000002u + i, data[0], data[1], data[2], data[3]);
        std::memcpy(brand + 16*i, data, 16);
    }
#endif
    // Keep virtual CPU strings safe for the line-oriented log and Markdown.
    const std::string allowed = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.()+@_/-";
    std::string label;
    bool space = false;
    for (char c : brand) {
        if (!c) break;
        if (allowed.find(c) == std::string::npos) {
            space = !label.empty();
            continue;
        }
        if (space) label += ' ';
        label += c;
        space = false;
    }
    return label.empty() ? "unknown" : label;
}
} // namespace

int main() {
    const std::string config = AF_BUILD_CONFIG;
    std::cout << "Measurement environment, compiler " << AF_COMPILER
              << ", build " << (config.empty() ? "unspecified" : config)
              << ", bits " << sizeof(void*)*8
              << ", logical CPUs " << std::thread::hardware_concurrency()
              << ", CPU " << cpuBrand() << '\n';
}
