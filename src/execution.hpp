#pragma once

#include <adjointforge/acceleration.hpp>
#include "cpu.hpp"
#include "dispatch.hpp"

namespace adjointforge::detail {

PackedBuffer packedBuffer(std::uint64_t count);

struct ScalarRow {
    const Program& p;
    double* v;
    double* adj;

    void run(const double* x, Index output, const double* seeds = nullptr) const {
        rowInputs(p, v, x);
        rowForward(p, v);
        if (adj) rowReverse(p, v, adj, output, seeds);
    }
    double value(Index k) const noexcept { return v[p.outputs[k]]; }
    double gradient(Index k) const noexcept { return adj[k]; }
};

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
        if (target.kernel && sweeps == Sweeps::firstOrder) {
            layout.prepare(p, target.width);
            layout.prepareValues(p, target.width);
        }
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

    Index valueCount() const noexcept {
        return layout.values.empty() ? function.nodeCount() : layout.valueCount;
    }

    std::uint64_t packedSlots() const noexcept {
        if (!target.kernel) return 0;
        const auto nodes = static_cast<std::uint64_t>(valueCount());
        return (nodes + (native ? 1u : 0u)) * target.width;
    }

    std::uint64_t adjointSlots() const noexcept {
        if (!target.kernel) return 0;
        const auto extra = native ? (reverse() ? 2u : 1u) : 0u;
        return (static_cast<std::uint64_t>(adjointCount()) + extra) * target.width;
    }

    std::uint64_t batchSlots(bool derivatives) const noexcept {
        if (!target.kernel) return function.nodeCount();
        return derivatives ? adjointSlots() : packedSlots();
    }

    std::uint64_t hvpSlots() const noexcept {
        if (!target.kernel) return std::uint64_t{2} * function.nodeCount();
        return packedSlots() + static_cast<std::uint64_t>(function.nodeCount()) * target.width;
    }

    void constants(double* values, Index end) const noexcept {
        const auto& nodes = program.nodes;
        const auto lanes = target.width;
        for (Index i = program.inputs; i < end; ++i)
            if (nodes[i].op == Op::constant)
                std::fill_n(values + layout.primal(i) * lanes, lanes, nodes[i].literal);
    }

    void initialize(double* values, double* derivatives, double* tangents = nullptr) const noexcept {
        if (!native) return;
        // A native tangent span can skip passive nodes. Their tangents
        // must read as zero, including in the region's finiteness check.
        if (tangents) std::fill_n(tangents, program.nodes.size() * target.width, 0.0);
        // Generated regions use slot addresses. Keep a dedicated sign
        // vector after the primal buffer, outside the scalar retry area.
        const auto lanes = target.width;
        constants(values, program.nodes.size());
        std::fill_n(values + valueCount() * lanes, lanes, -0.0);
        // The adjoint clear stops before the unit and optional zero
        // vectors. Both are read-only for the life of this workspace.
        if (derivatives) {
            auto* one = derivatives + adjointCount() * lanes;
            std::fill_n(one, lanes, 1.0);
            if (reverse()) std::fill_n(one + lanes, lanes, 0.0);
        }
    }

};

} // namespace adjointforge::detail
