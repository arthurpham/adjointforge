#pragma once

#include "acceleration.hpp"

namespace adjointforge {
namespace detail { struct JvpRequest; }

// One forward-mode stream. The packed array stores values followed by
// tangents. Partial blocks and retries borrow the value area.
class JvpWorkspace {
    friend class JvpAccelerator;
    std::shared_ptr<const detail::Execution> plan_;
    detail::PackedBuffer packed_;
    bool prepared_ = false, overwritten_ = false;
    explicit JvpWorkspace(std::shared_ptr<const detail::Execution> plan);
public:
    JvpWorkspace(JvpWorkspace&&) noexcept = default;
    JvpWorkspace& operator=(JvpWorkspace&&) = delete;
};

// Return every output and its directional derivative for each scenario.
class JvpAccelerator {
    friend class HvpAccelerator;
    explicit JvpAccelerator(const std::shared_ptr<const detail::Execution>& plan) noexcept : plan_(plan) {}
    friend struct detail::WorkerPool<JvpAccelerator, JvpWorkspace, detail::JvpRequest>;
    std::shared_ptr<const detail::Execution> plan_;
    void validate(const JvpWorkspace& scratch, const detail::JvpRequest& job) const;
    void evaluateRange(JvpWorkspace& scratch, const detail::JvpRequest& job,
                       std::size_t row, std::size_t end) const;
public:
    explicit JvpAccelerator(const Function& function, Backend backend = Backend::automatic,
                            Compilation mode = Compilation::interpret);
    JvpAccelerator(const Function& function, Backend requested, Compilation mode, MathMode math);
    JvpAccelerator(const JvpAccelerator&) = default;
    JvpAccelerator& operator=(const JvpAccelerator&) = default;

    Backend backend() const noexcept;
    MathMode mathMode() const noexcept;
    std::size_t width() const noexcept;
    bool compiled() const noexcept;
    bool compiledJvp() const noexcept;
    std::size_t codeBytes() const noexcept;
    std::uint64_t workspaceBytes() const noexcept;
    JvpWorkspace createWorkspace() const;

    void evaluate(JvpWorkspace& w, BatchView batch, ConstBufferView directions,
                  BufferView tangents) const;
    void evaluate(JvpWorkspace& w, const std::vector<double>& inputs,
                  const std::vector<double>& directions, std::size_t rows,
                  std::vector<double>& values, std::vector<double>& tangents) const;
};

} // namespace adjointforge
