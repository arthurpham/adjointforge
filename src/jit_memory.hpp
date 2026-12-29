#pragma once

#include <cstddef>
#include <cstdint>

namespace adjointforge::detail {

// One private numerical code image. The encoder has exclusive access until
// publish() succeeds. The resulting plan only exposes a const CodeMemory.
class CodeMemory {
    std::uint8_t* address_ = nullptr;
    std::size_t reserved_ = 0, writable_ = 0;
    bool published_ = false;
    void release() noexcept;

public:
    static constexpr std::size_t limit = 16u * 1024u * 1024u;
    CodeMemory() = default;
    CodeMemory(const CodeMemory&) = delete;
    CodeMemory& operator=(const CodeMemory&) = delete;
    ~CodeMemory() noexcept;

    // Earlier pointers become invalid on growth or publication. A null
    // result leaves the caller free to fall back to the interpreter.
    std::uint8_t* grow(std::size_t required, std::size_t hint = 0) noexcept;
    std::size_t writable() const noexcept { return writable_; }
    bool publish(std::size_t used) noexcept;
    const std::uint8_t* data() const noexcept { return published_ ? address_ : nullptr; }
};

} // namespace adjointforge::detail
