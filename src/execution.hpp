#pragma once

#include <adjointforge/acceleration.hpp>
#include "cpu.hpp"
#include "dispatch.hpp"

namespace adjointforge::detail {

struct Target {
    Backend backend;
    Index width;
    Kernel kernel;
};

inline Target resolve(Backend requested) noexcept {
    [[maybe_unused]] const auto cpu = cpuFeatures();
    const bool automatic = requested == Backend::automatic;
#ifdef AF_HAVE_AVX512
    if ((automatic || requested == Backend::avx512) && cpu.avx512)
        return {Backend::avx512, 8, runAvx512};
#endif
#ifdef AF_HAVE_AVX2
    if ((automatic || requested == Backend::avx2) && cpu.avx2)
        return {Backend::avx2, 4, runAvx2};
#endif
#ifdef AF_HAVE_SSE2
    if ((automatic || requested == Backend::sse2) && cpu.sse2)
        return {Backend::sse2, 2, runSse2};
#endif
    (void)automatic;
    return {Backend::scalar, 1, nullptr};
}

struct Execution {
    Function function;
    const Program& program;
    Target target;
    MathMode math;

    ReverseSlots layout;
    std::shared_ptr<const NativePlan> native;

    const ReverseSlots* reverse() const noexcept {
        return layout.entries.empty() ? nullptr : &layout;
    }
    Index adjointCount() const noexcept {
        return reverse() ? layout.count : function.nodeCount();
    }

    Execution(const Function& f, const Program& p, Backend request, Compilation mode,
              Sweeps sweeps, MathMode mathMode)
        : function(f), program(p), target(resolve(request)), math(mathMode) {
        if (math != MathMode::standard && math != MathMode::vectorExp &&
            math != MathMode::vectorMath)
            throw std::invalid_argument("Invalid math mode");
        if (target.kernel && sweeps == Sweeps::firstOrder) layout.prepare(p, target.width);
#ifdef AF_ENABLE_JIT
        if (mode == Compilation::jit && target.kernel)
            native = compileNative(p, target.width, sweeps, reverse());
#else
        (void)mode;
        (void)sweeps;
#endif
    }

    // A speculative SIMD lane can encounter a singularity or a user
    // exception on an unused path. Retry in row order to preserve scalar
    // branch selection, the exception type and the completed prefix.
    bool tryPacked(const Block& block) const {
        try {
            target.kernel(block);
            return true;
        } catch (const std::domain_error&) {
            return false;
        } catch (const std::overflow_error&) {
            return false;
        } catch (...) {
            if (program.rules.empty()) throw;
            return false;
        }
    }

    std::uint64_t packedSlots() const noexcept {
        if (!target.kernel) return 0;
        const auto nodes = static_cast<std::uint64_t>(function.nodeCount());
        return (nodes + (native ? 1u : 0u)) * target.width;
    }

    std::uint64_t adjointSlots() const noexcept {
        if (!target.kernel) return 0;
        const auto extra = native ? (reverse() ? 2u : 1u) : 0u;
        return (static_cast<std::uint64_t>(adjointCount()) + extra) * target.width;
    }

    std::uint64_t hvpSlots() const noexcept {
        if (!target.kernel) return 0;
        return packedSlots() + static_cast<std::uint64_t>(function.nodeCount()) * target.width;
    }

    Index slots(bool hvp = false) const {
        const auto count = hvp ? hvpSlots() : packedSlots();
        if (count > std::vector<double>().max_size())
            throw std::length_error("Packed workspace too large");
        return static_cast<Index>(count);
    }

    void initialize(std::vector<double>& values, double* derivatives) const {
        if (!native) return;
        // Generated regions use only slot addresses. Constants are immutable
        // across evaluations and a dedicated -0.0 vector flips sign bits.
        const auto& nodes = program.nodes;
        const auto lanes = target.width;
        for (detail::Index i = 0; i < nodes.size(); ++i)
            if (nodes[i].op == detail::Op::constant)
                std::fill_n(values.data() + i * lanes, lanes, nodes[i].literal);
        const auto extra = nodes.size() * lanes;
        std::fill_n(values.data() + extra, lanes, -0.0);
        // The adjoint clear stops before the unit and optional zero
        // vectors. Both are read-only for the life of this workspace.
        if (derivatives) {
            auto* one = derivatives + adjointCount() * lanes;
            std::fill_n(one, lanes, 1.0);
            if (reverse()) std::fill_n(one + lanes, lanes, 0.0);
        }
    }

    void initialize(std::vector<double>& values, std::vector<double>& adjoints) const {
        initialize(values, adjoints.empty() ? nullptr : adjoints.data());
    }
};

} // namespace adjointforge::detail
