#include <adjointforge/reduction.hpp>
#include "execution.hpp"
#include "worker_pool.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace adjointforge {

std::size_t Aggregation::size() const noexcept {
    if (entries_.empty()) return 0;
    const auto& last = entries_.back();
    return last.offset + (last.levels.empty() ? 1 : last.levels.size());
}

std::size_t Aggregation::append(Kind kind, std::size_t first, std::size_t second,
                                std::vector<double> levels) {
    const auto offset = size();
    const auto count = levels.empty() ? 1 : levels.size();
    if (count > std::vector<double>().max_size() - offset)
        throw std::length_error("Aggregation too large");
    double inverseStep = 0.0;
    // Interpolate on regular grids. Avoid overflow while computing the
    // estimate and keep its index exactly representable even on Win32.
    if (count >= 8 && count <= (1u << 30) &&
        levels.front() >= -(std::numeric_limits<double>::max)()/2 &&
        levels.back() <= (std::numeric_limits<double>::max)()/2) {
        const double span = levels.back() - levels.front();
        if (span >= (std::numeric_limits<double>::min)()*static_cast<double>(count)) {
            inverseStep = static_cast<double>(count-1)/span;
            for (std::size_t k = 1; k+1 < count; ++k) {
                const double position = (levels[k] - levels.front()) * inverseStep;
                if (std::abs(position - static_cast<double>(k)) > 0.25) {
                    inverseStep = 0.0;
                    break;
                }
            }
        }
    }
    entries_.push_back({kind, first, second, offset, std::move(levels), inverseStep});
    return offset;
}

std::size_t Aggregation::addSum(std::size_t output) {
    return append(Kind::sum, output, output);
}
std::size_t Aggregation::addPositivePart(std::size_t output) {
    return append(Kind::positivePart, output, output);
}
std::size_t Aggregation::addSquare(std::size_t output) {
    return append(Kind::square, output, output);
}
std::size_t Aggregation::addProduct(std::size_t first, std::size_t second) {
    return append(Kind::product, first, second);
}
std::size_t Aggregation::addSquaredProduct(std::size_t first, std::size_t second) {
    return append(Kind::squaredProduct, first, second);
}
std::size_t Aggregation::addCumulativeCounts(std::size_t output, std::vector<double> levels) {
    if (levels.empty()) throw std::invalid_argument("Empty cumulative thresholds");
    for (std::size_t i = 0; i < levels.size(); ++i)
        if (!std::isfinite(levels[i]) || (i && levels[i] < levels[i-1]))
            throw std::invalid_argument("Expected finite nondecreasing thresholds");
    return append(Kind::cumulative, output, output, std::move(levels));
}

namespace detail {

// A small number of long groups can leave most of the pool waiting on
// the last group. Let workers hand off a running sum at SIMD boundaries.
// Only one worker owns a group at a time, so every addition and callback
// within a group still happens in row order.
struct GroupSlices {
    static constexpr Index pieces = 16, capacity = 64;
    std::mutex mutex;
    std::array<std::uint8_t, capacity> progress{};
    Index limit;
    std::exception_ptr failure;

    explicit GroupSlices(Index groups) : limit(groups) {}

    bool claim(Index& group, Index& piece) {
        std::lock_guard<std::mutex> lock(mutex);
        // Publish the previous slice and its partials before selecting
        // the least advanced available group. The sentinel also marks
        // a finished group. No lock is held during evaluation.
        if (group < limit) progress[group] = static_cast<std::uint8_t>(piece + 1);
        piece = pieces;
        for (Index g = 0; g < limit; ++g) {
            if (progress[g] < piece) {
                group = g;
                piece = progress[g];
            }
        }
        if (piece == pieces) return false;
        progress[group] = pieces;
        return true;
    }

    void fail(Index group) {
        std::lock_guard<std::mutex> lock(mutex);
        // Let earlier groups finish to preserve the first failing row.
        if (group < limit) {
            limit = group;
            failure = std::current_exception();
        }
    }
};

struct ReductionJob {
    Index rows;
    ConstBufferView shared, varying;
    void* context;
    FillRows fill;
    double* partials;
    GroupSlices* slices = nullptr;
};

struct ReductionScratch {
    BatchWorkspace work;
    // The shared prefix and first varying row are also the scalar retry row.
    std::vector<double> inputs;
};

struct ReductionModel {
    Accelerator plan;
    ReductionOptions options;
    std::shared_ptr<const Aggregation> aggregation;
    bool counts = false;
    Index shared, varying, sums, gradients, stride, tile;
    std::uint64_t bytes;

    WorkspaceMode mode() const noexcept {
        return options.gradientOutput ? WorkspaceMode::valuesAndGradients : WorkspaceMode::valuesOnly;
    }

    ReductionModel(const Accelerator& a, Index prefix, ReductionOptions opts,
                   const Aggregation* layout = nullptr)
        : plan(a), options(opts), shared(prefix) {
        const auto& f = plan.plan_->function;
        sums = f.outputCount();
        if (shared > f.inputCount()) throw std::invalid_argument("Too many shared inputs");
        if (opts.gradientOutput && *opts.gradientOutput >= sums)
            throw std::out_of_range("Reduction gradient output");
        if (layout) {
            if (!layout->size()) throw std::invalid_argument("Empty aggregation");
            for (const auto& entry : layout->entries_) {
                if (entry.first >= sums || entry.second >= sums)
                    throw std::out_of_range("Aggregation output index");
                if (!entry.levels.empty()) counts = true;
            }
            sums = layout->size();
            aggregation = std::make_shared<const Aggregation>(*layout);
        }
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

    bool shareGroups(Index rows) const noexcept {
        // With many groups the ordinary pool already has enough chunks.
        // Amortize each handoff over at least eight large packed blocks.
        return options.workers > 1 && options.groups > options.workers &&
               options.groups <= GroupSlices::capacity && options.groups/options.workers < 8 &&
               plan.width() > 1 && rows/options.groups/plan.width() >= 8*GroupSlices::pieces &&
               plan.plan_->program.nodes.size() >= 1024;
    }

    void validate(const ReductionJob& job, ReductionResult result) const {
        constexpr auto capacity = static_cast<Index>((std::numeric_limits<std::ptrdiff_t>::max)()) /
                                  sizeof(double);
        if (counts && static_cast<std::uint64_t>(job.rows) > (std::uint64_t{1} << 53))
            throw std::length_error("Cumulative counts exceed exact double precision");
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

    static Index bin(const Aggregation::Entry& field, double value) {
        const auto& grid = field.levels;
        if (field.inverseStep != 0.0) {
            if (value <= grid.front()) return 0;
            if (value > grid.back()) return grid.size();
            const auto guess = static_cast<Index>((value - grid.front()) * field.inverseStep);
            const auto k = (std::min)(guess, grid.size()-2);
            const auto index = k + (value > grid[k] ? 1u : 0u);
            // Verify against the original thresholds. Even a rounded estimate
            // exactly on a boundary must preserve the inclusive convention.
            if (index && grid[index-1] < value && value <= grid[index]) return index;
        }
        return static_cast<Index>(std::lower_bound(grid.begin(), grid.end(), value) - grid.begin());
    }

    // The source returns a column of lanes, or a one-element scalar array.
    // Always visit the lanes of a field in increasing row order.
    template<Index width, class Source>
    void aggregate(double* total, Source source) const {
        using Kind = Aggregation::Kind;
        for (const auto& field : aggregation->entries_) {
            const auto x = source(field.first);
            auto* dest = total + field.offset;
            switch (field.kind) {
            case Kind::sum:
                for (Index j = 0; j < width; ++j) *dest += x[j];
                break;
            case Kind::positivePart:
                for (Index j = 0; j < width; ++j) *dest += x[j] > 0 ? x[j] : 0.0;
                break;
            case Kind::square:
                for (Index j = 0; j < width; ++j) *dest += x[j] * x[j];
                break;
            case Kind::product:
            case Kind::squaredProduct: {
                const auto y = source(field.second);
                for (Index j = 0; j < width; ++j) {
                    const double v = x[j] * y[j];
                    *dest += field.kind == Kind::product ? v : v*v;
                }
                break;
            }
            case Kind::cumulative: {
                for (Index j = 0; j < width; ++j) {
                    const auto edge = bin(field, x[j]);
                    if (edge != field.levels.size()) dest[edge] += 1.0;
                }
                break;
            }
            }
        }
    }

    void finish(double* total) const {
        if (counts) {
            // Each sample incremented at most one bin per field. Prefix
            // sums produce the same inclusive counts as individual tests.
            for (const auto& field : aggregation->entries_) {
                auto* bins = total + field.offset;
                for (Index j = 1; j < field.levels.size(); ++j) bins[j] += bins[j-1];
            }
        }
        // Every input to a statistic was finite. Only overflow can produce
        // a nonfinite sum, including products overflowing with opposite signs.
        for (Index j = 0; j < stride; ++j)
            if (!std::isfinite(total[j])) throw std::overflow_error("Nonfinite reduction sum");
    }

    void scalar(ReductionScratch& scratch, const double* row, double* total) const {
        const auto w = scratch.work.scalar(options.gradientOutput.has_value());
        if (varying && row != scratch.inputs.data() + shared)
            std::copy_n(row, varying, scratch.inputs.data() + shared);
        w.run(scratch.inputs.data(), options.gradientOutput.value_or(0));
        if (aggregation)
            aggregate<1>(total, [&](Index k) { return std::array<double, 1>{w.value(k)}; });
        else
            for (Index j = 0; j < sums; ++j) total[j] += w.value(j);
        for (Index j = 0; j < gradients; ++j) total[sums + j] += w.gradient(j);
    }

    void evaluateRange(ReductionScratch& scratch, const ReductionJob& job,
                       Index begin, Index end) const {
        const auto& exec = *plan.plan_;
        auto& w = scratch.work;
        const auto lanes = plan.width();
        if (shared) std::copy_n(job.shared.data, shared, scratch.inputs.data());
        const auto broadcast = [&] {
            w.prepare();
            for (Index j = 0; j < shared; ++j)
                std::fill_n(w.values_.get() + j * lanes, lanes, job.shared.data[j]);
        };
        if (exec.target.kernel) broadcast();

        PackedReduction reduction{shared, nullptr, nullptr};
        Block block{exec.program, w.values_.get(), options.gradientOutput ? w.adjoints_.get() : nullptr,
                    options.gradientOutput.value_or(0), exec.native.get(), nullptr,
                    nullptr, nullptr, nullptr, nullptr, exec.math, &reduction, exec.reverse()};
        // Small adjacent groups can share a cache line. Accumulate in
        // private storage and publish each completed group just once.
        std::array<double, 16> local;
        const auto run = [&](Index g, Index piece, Index pieces) {
            auto* partial = job.partials + g * stride;
            auto* total = options.workers > 1 && stride <= local.size() ? local.data() : partial;
            if (!piece) std::fill_n(total, stride, 0.0);
            else if (total != partial) std::copy_n(partial, stride, total);
            reduction.sums = aggregation ? nullptr : total;
            reduction.gradients = total + sums;
            const auto start = first(job.rows, g), last = first(job.rows, g+1);
            const auto blocks = (last-start)/lanes;
            const auto boundary = [&](Index k) {
                // Only the last slice takes the original scalar tail.
                if (k == pieces) return last;
                return start + (blocks/pieces*k + (std::min)(k, blocks%pieces))*lanes;
            };
            const auto stop = boundary(piece+1);
            for (Index i = boundary(piece); i < stop;) {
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

                // Scalar tails and retries borrow the value buffer. Refresh
                // the shared prefix before another group uses packed rows.
                if (w.overwritten_ && n == lanes) broadcast();
                block.rowInputs = batch;
                if (n != lanes || !exec.target.kernel || !exec.tryPacked(block)) {
                    // Nothing was accumulated by a failed block. Reuse the
                    // same samples even if the generator is stateful.
                    for (Index j = 0; j < n; ++j)
                        scalar(scratch, varying ? batch + j * varying : nullptr, total);
                } else if (aggregation) {
                    const auto source = [&](Index k) {
                        return w.values_.get() + exec.layout.primal(exec.program.outputs[k]) * lanes;
                    };
                    switch (lanes) {
                    case 2: aggregate<2>(total, source); break;
                    case 4: aggregate<4>(total, source); break;
                    case 8: aggregate<8>(total, source); break;
                    default: throw std::logic_error("Unsupported aggregation width");
                    }
                }
                i += n;
            }
            if (piece+1 == pieces) finish(total);
            if (total != partial) std::copy_n(total, stride, partial);
        };
        if (!job.slices) {
            for (Index g = begin; g < end; ++g) run(g, 0, 1);
            return;
        }
        Index g = GroupSlices::capacity, piece = 0;
        while (job.slices->claim(g, piece)) {
            try {
                run(g, piece, GroupSlices::pieces);
            } catch (...) {
                // There may be more failures than workers. Keep draining
                // earlier groups even if every worker saw an exception.
                job.slices->fail(g);
            }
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
        if (m.shareGroups(job.rows)) {
            GroupSlices slices(groups);
            job.slices = &slices;
            if (const auto* failed = pool.dispatch(job, m.options.workers, 1))
                std::rethrow_exception(failed->error);
            if (slices.failure) std::rethrow_exception(slices.failure);
        } else if (const auto* failed = pool.dispatch(job, groups, 1)) {
            std::rethrow_exception(failed->error);
        }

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

LoopReducer::LoopReducer(const Accelerator& plan, std::size_t sharedInputs, ReductionOptions options,
                         const Aggregation& aggregation)
    : state_(std::make_unique<detail::ReductionState>(
          detail::ReductionModel(plan, sharedInputs, options, &aggregation))) {}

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
