#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace adjointforge::detail {

// Private storage for code produced by the numerical compiler. A null result
// leaves the caller free to use the interpreter when execution is unavailable.
class CodeMemory {
    std::uint8_t* address_ = nullptr;
    std::size_t size_;

public:
    explicit CodeMemory(const std::vector<std::uint8_t>& bytes) noexcept;
    CodeMemory(const CodeMemory&) = delete;
    CodeMemory& operator=(const CodeMemory&) = delete;
    ~CodeMemory() noexcept;

    const std::uint8_t* data() const noexcept { return address_; }
};

} // namespace adjointforge::detail
