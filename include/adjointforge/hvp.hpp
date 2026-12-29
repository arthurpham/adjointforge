#pragma once

#include "jvp.hpp"
#include "second_order.hpp"

namespace adjointforge {
namespace detail { struct HvpRequest; }

// Prepared storage for one batch stream. Each caller needs its own workspace.
class HvpWorkspace {
    friend class HvpAccelerator;
    std::shared_ptr<const detail::Execution> plan_;
    detail::PackedBuffer values_, adjoints_;
    bool prepared_ = false;
    void prepare() noexcept;
    detail::SecondOrderRow scalar() noexcept;
    explicit HvpWorkspace(std::shared_ptr<const detail::Execution> plan);
public:
    HvpWorkspace(HvpWorkspace&&) noexcept = default;
    HvpWorkspace& operator=(HvpWorkspace&&) = delete;
};

// One selected value, gradient and Hessian-vector product per scenario.
// Inputs, directions, gradients and products have inputCount() columns.
// The destination for values has just one column, even for multiple outputs.
class HvpAccelerator {
    friend struct detail::WorkerPool<HvpAccelerator, HvpWorkspace, detail::HvpRequest>;
    std::shared_ptr<const detail::Execution> plan_;
    void validate(const HvpWorkspace& scratch, const detail::HvpRequest& job) const;
    void evaluateRange(HvpWorkspace& scratch, const detail::HvpRequest& job,
                       std::size_t row, std::size_t end) const;
public:
    explicit HvpAccelerator(const Function& function, Backend requested = Backend::automatic,
                            Compilation mode = Compilation::interpret);
    HvpAccelerator(const Function& function, Backend requested, Compilation mode, MathMode math);
    HvpAccelerator(const HvpAccelerator&) = default;
    HvpAccelerator& operator=(const HvpAccelerator&) = default;

    Backend backend() const noexcept;
    MathMode mathMode() const noexcept;
    std::size_t width() const noexcept;
    bool compiled() const noexcept;
    // At least one native region in the tangent or differentiated reverse sweep.
    bool compiledHvp() const noexcept;
    std::size_t codeBytes() const noexcept;
    std::uint64_t workspaceBytes() const noexcept;
    HvpWorkspace createWorkspace() const;

    // Share the complete plan, including any native code. These handles
    // use their own smaller workspaces and keep the plan alive.
    Accelerator firstOrder() const noexcept { return Accelerator(plan_); }
    JvpAccelerator jvp() const noexcept { return JvpAccelerator(plan_); }

    // A dense row-major matrix at one point. SIMD lanes span columns.
    void hessian(HvpWorkspace& w, const std::vector<double>& inputs,
                 std::vector<double>& matrix, std::size_t output = 0) const;

    void evaluate(HvpWorkspace& w, BatchView batch, ConstBufferView directions,
                  BufferView gradients, BufferView products, std::size_t output = 0) const;
    void evaluate(HvpWorkspace& w, const std::vector<double>& inputs,
                  const std::vector<double>& directions, std::size_t rows,
                  std::vector<double>& values, std::vector<double>& gradients,
                  std::vector<double>& products, std::size_t output = 0) const;
};

} // namespace adjointforge
