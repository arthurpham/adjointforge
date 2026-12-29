#include <adjointforge/reduction.hpp>
#include "execution.hpp"
#include "worker_pool.hpp"
#include <algorithm>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace adjointforge {
namespace detail {

struct ReductionJob {
    Index rows;
    ConstBufferView shared, varying;
    void* context;
    FillRows fill;
    double* partials;
};

struct ReductionScratch {
    BatchWorkspace work;
    // The shared prefix and first varying row are also the scalar retry row.
    std::vector<double> inputs;
};

struct ReductionModel {
    Accelerator plan;
    ReductionOptions options;
    Index shared, varying, sums, gradients, stride, tile;
    std::uint64_t bytes;

    WorkspaceMode mode() const noexcept {
        return options.gradientOutput ? WorkspaceMode::valuesAndGradients : WorkspaceMode::valuesOnly;
    }

    ReductionModel(const Accelerator& a, Index prefix, ReductionOptions opts)
        : plan(a), options(opts), shared(prefix) {
        const auto& f = plan.plan_->function;
        sums = f.outputCount();
        if (shared > f.inputCount()) throw std::invalid_argument("Too many shared inputs");
        if (opts.gradientOutput && *opts.gradientOutput >= sums)
            throw std::out_of_range("Reduction gradient output");
        if (!opts.workers || opts.workers > opts.groups)
            throw std::invalid_argument("Require 1 <= workers <= groups");
        if (opts.groups > (std::numeric_limits<std::uint32_t>::max)())
            throw std::length_error("Too many reduction groups");

        varying = f.inputCount() - shared;
        gradients = opts.gradientOutput ? shared : 0;
        const auto capacity = std::vector<double>().max_size();
        if (shared > capacity || varying > (capacity - shared) / plan.width() ||
            gradients > capacity || sums > capacity - gradients ||
            opts.groups >= capacity / (sums + gradients))
            throw std::length_error("Reduction buffers exceed capacity");
        tile = shared + plan.width() * varying;
        stride = sums + gradients;
        bytes = static_cast<std::uint64_t>(opts.groups + 1) * stride * sizeof(double);
        const auto available = ((std::numeric_limits<std::uint64_t>::max)() - bytes) / opts.workers;
        const auto perWorker = plan.workspaceBytes(mode());
        if (perWorker > available || tile > (available - perWorker) / sizeof(double))
            throw std::length_error("Reduction workspace size overflow");
        bytes += (perWorker + tile * sizeof(double)) * opts.workers;
    }

    Index first(Index rows, Index group) const noexcept {
        // floor(rows * group / groups), without forming the large product.
        const auto n = options.groups;
        const auto remainder = static_cast<std::uint64_t>(rows % n);
        return (rows / n) * group + static_cast<Index>((remainder * group) / n);
    }

    void validate(const ReductionJob& job, ReductionResult result) const {
        constexpr auto capacity = static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)()) /
                                  sizeof(double);
        if (!job.fill && varying && job.rows > capacity / varying)
            throw std::length_error("Reduction inputs exceed capacity");
        if (job.shared.size != shared || (!job.fill && job.varying.size != job.rows * varying) ||
            result.sums.size != sums || result.gradients.size != gradients ||
            (result.groupSums.size && result.groupSums.size != sums * options.groups) ||
            (result.groupGradients.size && result.groupGradients.size != gradients * options.groups))
            throw std::invalid_argument("Incorrect reduction buffer size");
        const auto x = bufferRange(job.shared.data, shared);
        const auto z = bufferRange(job.varying.data, job.varying.size);
        BufferRange outputs[4];
        Index count = 0;
        for (auto dest : {result.sums, result.gradients, result.groupSums, result.groupGradients}) {
            const auto range = bufferRange(dest.data, dest.size);
            if (range.overlaps(x) || range.overlaps(z))
                throw std::invalid_argument("Reduction destination overlaps inputs");
            for (Index i = 0; i < count; ++i)
                if (range.overlaps(outputs[i]))
                    throw std::invalid_argument("Overlapping reduction destinations");
            outputs[count++] = range;
        }
        for (Index j = 0; j < shared; ++j) inputValue(job.shared.data[j]);
    }

    void scalar(ReductionScratch& scratch, const double* row, double* total) const {
        auto& w = scratch.work.scalar_;
        const auto& f = plan.plan_->function;
        if (varying && row != scratch.inputs.data() + shared)
            std::copy_n(row, varying, scratch.inputs.data() + shared);
        w.setInputs(scratch.inputs.data(), f.inputCount());
        f.forward(w);
        if (options.gradientOutput) f.reverse(w, *options.gradientOutput);
        for (Index j = 0; j < sums; ++j) total[j] += w.value(j);
        for (Index j = 0; j < gradients; ++j) total[sums + j] += w.gradient(j);
    }

    void evaluateRange(ReductionScratch& scratch, const ReductionJob& job,
                       Index begin, Index end) const {
        const auto& exec = *plan.plan_;
        auto& w = scratch.work;
        const auto lanes = plan.width();
        if (shared) std::copy_n(job.shared.data, shared, scratch.inputs.data());
        if (exec.target.kernel)
            for (Index j = 0; j < shared; ++j)
                std::fill_n(w.values_.data() + j * lanes, lanes, job.shared.data[j]);

        PackedReduction reduction{shared, nullptr, nullptr};
        Block block{exec.program, w.values_.data(), options.gradientOutput ? w.adjoints_.data() : nullptr,
                    options.gradientOutput.value_or(0), exec.native.get(), nullptr,
                    nullptr, nullptr, nullptr, nullptr, exec.math, &reduction};
        for (Index g = begin; g < end; ++g) {
            auto* total = job.partials + g * stride;
            std::fill_n(total, stride, 0.0);
            reduction.sums = total;
            reduction.gradients = total + sums;
            const auto stop = first(job.rows, g + 1);
            for (Index i = first(job.rows, g); i < stop;) {
                const auto n = (std::min)(lanes, stop - i);
                const double* batch = nullptr;
                if (job.fill) {
                    auto* data = varying ? scratch.inputs.data() + shared : nullptr;
                    if (varying) std::fill_n(data, n * varying, std::numeric_limits<double>::quiet_NaN());
                    job.fill(job.context, i, n, {data, n * varying});
                    batch = data;
                } else if (varying) {
                    batch = job.varying.data + i * varying;
                }

                block.rowInputs = batch;
                if (n != lanes || !exec.target.kernel || !exec.tryPacked(block)) {
                    // Nothing was accumulated by a failed block. Reuse the
                    // same samples even if the generator is stateful.
                    for (Index j = 0; j < n; ++j)
                        scalar(scratch, varying ? batch + j * varying : nullptr, total);
                }
                i += n;
            }
            for (Index j = 0; j < stride; ++j) checked(total[j]);
        }
    }
};

struct ReductionState {
    std::vector<double> storage;
    WorkerPool<ReductionModel, ReductionScratch, ReductionJob> pool;

    explicit ReductionState(const ReductionModel& model)
        : storage((model.options.groups + 1) * model.stride),
          pool(model, model.options.workers, 1, [&](Index) {
              return ReductionScratch{model.plan.createWorkspace(model.mode()), std::vector<double>(model.tile)};
          }) {}

    void run(ReductionJob job, ReductionResult result) {
        std::lock_guard<std::mutex> call(pool.calls);
        const auto& m = pool.model;
        m.validate(job, result);
        job.partials = storage.data();
        const auto groups = m.options.groups;
        if (const auto* failed = pool.dispatch(job, groups, 1))
            std::rethrow_exception(failed->error);

        // Publish only after every group and the ordered final fold succeed.
        auto* total = job.partials + groups * m.stride;
        std::fill_n(total, m.stride, 0.0);
        for (Index g = 0; g < groups; ++g) {
            const auto* partial = job.partials + g * m.stride;
            for (Index j = 0; j < m.stride; ++j) total[j] = checked(total[j] + partial[j]);
        }
        std::copy_n(total, m.sums, result.sums.data);
        if (m.gradients) std::copy_n(total + m.sums, m.gradients, result.gradients.data);
        if (result.groupSums.size || result.groupGradients.size) {
            for (Index g = 0; g < groups; ++g) {
                const auto* partial = job.partials + g * m.stride;
                if (result.groupSums.size)
                    std::copy_n(partial, m.sums, result.groupSums.data + g * m.sums);
                if (result.groupGradients.size)
                    std::copy_n(partial + m.sums, m.gradients, result.groupGradients.data + g * m.gradients);
            }
        }
    }
};

} // namespace detail

LoopReducer::LoopReducer(const Accelerator& plan, std::size_t sharedInputs, ReductionOptions options)
    : state_(std::make_unique<detail::ReductionState>(detail::ReductionModel(plan, sharedInputs, options))) {}

LoopReducer::~LoopReducer() = default;
LoopReducer::LoopReducer(LoopReducer&&) noexcept = default;
LoopReducer& LoopReducer::operator=(LoopReducer&&) noexcept = default;

std::size_t LoopReducer::groups() const noexcept { return state_->pool.model.options.groups; }
std::size_t LoopReducer::workers() const noexcept { return state_->pool.model.options.workers; }
std::size_t LoopReducer::sumCount() const noexcept { return state_->pool.model.sums; }
std::size_t LoopReducer::gradientCount() const noexcept { return state_->pool.model.gradients; }
std::uint64_t LoopReducer::workspaceBytes() const noexcept { return state_->pool.model.bytes; }

std::size_t LoopReducer::firstRow(std::size_t rows, std::size_t group) const {
    if (group > groups()) throw std::out_of_range("Reduction group index");
    return state_->pool.model.first(rows, group);
}

void LoopReducer::reduce(std::size_t rows, ConstBufferView shared, ConstBufferView varying,
                         ReductionResult result) {
    state_->run({rows, shared, varying, nullptr, nullptr, nullptr}, result);
}

void LoopReducer::generate(std::size_t rows, ConstBufferView shared, void* context,
                           detail::FillRows fill, ReductionResult result) {
    state_->run({rows, shared, {}, context, fill, nullptr}, result);
}

} // namespace adjointforge
