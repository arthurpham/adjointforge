#include "jit_memory.hpp"
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif

namespace adjointforge::detail {

CodeMemory::CodeMemory(const std::vector<std::uint8_t>& bytes) noexcept : size_(bytes.size()) {
    if (size_ == 0 || size_ > 16u * 1024u * 1024u) return;

#if defined(_WIN32) && !defined(_M_ARM64EC) && \
    (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__))
    void* memory = VirtualAlloc(nullptr, size_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!memory) return;
    std::memcpy(memory, bytes.data(), size_);
    DWORD previous;
    if (!VirtualProtect(memory, size_, PAGE_EXECUTE_READ, &previous) ||
        !FlushInstructionCache(GetCurrentProcess(), memory, size_)) {
        VirtualFree(memory, 0, MEM_RELEASE);
        return;
    }
    address_ = static_cast<std::uint8_t*>(memory);
#elif defined(__linux__) && defined(__x86_64__) && !defined(__ILP32__)
    // Omit PROT_READ during construction even under READ_IMPLIES_EXEC.
    void* memory = mmap(nullptr, size_, PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return;
    if (memory) std::memcpy(memory, bytes.data(), size_);
    if (!memory || mprotect(memory, size_, PROT_READ | PROT_EXEC) != 0) {
        munmap(memory, size_);
        return;
    }
    // Linux x86-64 has coherent instruction and data caches.
    address_ = static_cast<std::uint8_t*>(memory);
#endif
}

CodeMemory::~CodeMemory() noexcept {
    if (!address_) return;
#if defined(_WIN32)
    VirtualFree(address_, 0, MEM_RELEASE);
#elif defined(__linux__)
    munmap(address_, size_);
#endif
}

} // namespace adjointforge::detail
