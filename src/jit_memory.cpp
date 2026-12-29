#include "jit_memory.hpp"
#include <algorithm>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace adjointforge::detail {

namespace {
std::size_t pageSize() noexcept {
#if defined(_WIN32)
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwPageSize;
#elif defined(__linux__)
    const auto value = sysconf(_SC_PAGESIZE);
    return value > 0 ? static_cast<std::size_t>(value) : 0;
#else
    return 0;
#endif
}

std::size_t pages(std::size_t bytes) noexcept {
    static const auto page = pageSize();
    if (!page || page > CodeMemory::limit || CodeMemory::limit % page) return 0;
    return (bytes + page - 1) / page * page;
}
} // namespace

std::uint8_t* CodeMemory::grow(std::size_t required, std::size_t hint) noexcept {
    if (published_ || !required || required > limit || hint > limit) return nullptr;
    if (required <= writable_) return address_;
    // Keep estimates bounded and grow geometrically only if the encoder
    // actually runs out of address space. All sizes are at most 16 MiB.
    const auto capacity = required <= reserved_ ? reserved_ :
        pages((std::max)({required, hint, (std::min)(limit, 2*reserved_)}));
    if (!capacity) return nullptr;
    auto* next = address_;
    auto available = capacity;
#if defined(_WIN32) && !defined(_M_ARM64EC) && \
    (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__))
    if (capacity > reserved_) {
        next = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, capacity, MEM_RESERVE, PAGE_READWRITE));
        if (!next) return nullptr;
    }
    // A mostly interpreted graph may need far less than the estimate.
    // Commit at most one extra chunk, even for a very large reservation.
    constexpr std::size_t chunk = 64u * 1024u;
    available = (std::min)(capacity, pages((required + chunk - 1) / chunk * chunk));
    const auto offset = next == address_ ? writable_ : 0;
    if (!VirtualAlloc(next + offset, available - offset, MEM_COMMIT, PAGE_READWRITE)) {
        if (next != address_) VirtualFree(next, 0, MEM_RELEASE);
        return nullptr;
    }
#elif defined(__linux__) && defined(__x86_64__) && !defined(__ILP32__)
    // Omit PROT_READ during construction even under READ_IMPLIES_EXEC.
    // The kernel supplies zero pages on first access.
    void* memory = mmap(nullptr, capacity, PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return nullptr;
    if (!memory) {
        munmap(memory, capacity);
        return nullptr;
    }
    next = static_cast<std::uint8_t*>(memory);
#else
    return nullptr;
#endif
    if (address_ && next != address_) {
        std::memcpy(next, address_, writable_);
        release();
    }
    address_ = next;
    reserved_ = capacity;
    writable_ = available;
    return address_;
}

bool CodeMemory::publish(std::size_t used) noexcept {
    if (!used || used > writable_ || published_) return false;
    const auto kept = pages(used);
    if (!kept) return false;
    // An empty final region can leave a discarded prologue past used.
    // Keep the padding identical to a fresh, zero-filled code page.
    std::memset(address_ + used, 0, kept - used);
#if defined(_WIN32)
    DWORD previous;
    if ((kept < writable_ && !VirtualFree(address_ + kept, writable_ - kept, MEM_DECOMMIT)) ||
        !VirtualProtect(address_, kept, PAGE_EXECUTE_READ, &previous) ||
        !FlushInstructionCache(GetCurrentProcess(), address_, used)) {
        release();
        return false;
    }
#elif defined(__linux__)
    if (kept < reserved_) {
        if (munmap(address_ + kept, reserved_ - kept) != 0) return false;
        reserved_ = kept;
    }
    // Linux x86-64 has coherent instruction and data caches.
    if (mprotect(address_, kept, PROT_READ | PROT_EXEC) != 0) {
        release();
        return false;
    }
#else
    return false;
#endif
    writable_ = 0;
    published_ = true;
    return true;
}

void CodeMemory::release() noexcept {
    if (!address_) return;
#if defined(_WIN32)
    VirtualFree(address_, 0, MEM_RELEASE);
#elif defined(__linux__)
    munmap(address_, reserved_);
#endif
    address_ = nullptr;
    reserved_ = writable_ = 0;
}

CodeMemory::~CodeMemory() noexcept { release(); }

} // namespace adjointforge::detail
