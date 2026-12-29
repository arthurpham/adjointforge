#include <adjointforge/compact.hpp>
#include <adjointforge/sparse.hpp>
#include <adjointforge/optimize.hpp>
#include <adjointforge/serialization.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

// Measure additional live, ordinary C++ allocation requests in this
// executable only. The graph uses default-aligned storage. Bookkeeping
// headers, allocator overhead and any process-level caches are excluded.
namespace heap {
struct alignas(__STDCPP_DEFAULT_NEW_ALIGNMENT__) Header { std::size_t size; };
std::atomic<std::size_t> current{0}, peak{0};

void* allocate(std::size_t bytes) {
    if (!bytes) bytes = 1;
    if (bytes > (std::numeric_limits<std::size_t>::max)() - sizeof(Header)) throw std::bad_alloc();
    auto* p = std::malloc(sizeof(Header) + bytes);
    if (!p) throw std::bad_alloc();
    const auto live = current.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    auto old = peak.load(std::memory_order_relaxed);
    while (old < live && !peak.compare_exchange_weak(old, live, std::memory_order_relaxed)) {}
    return ::new (p) Header{bytes} + 1;
}

void release(void* p) noexcept {
    if (!p) return;
    auto* header = static_cast<Header*>(p) - 1;
    current.fetch_sub(header->size, std::memory_order_relaxed);
    std::free(header);
}
} // namespace heap

void* operator new(std::size_t bytes) { return heap::allocate(bytes); }
void* operator new[](std::size_t bytes) { return heap::allocate(bytes); }
void operator delete(void* p) noexcept { heap::release(p); }
void operator delete[](void* p) noexcept { heap::release(p); }
void operator delete(void* p, std::size_t) noexcept { heap::release(p); }
void operator delete[](void* p, std::size_t) noexcept { heap::release(p); }

namespace {
namespace af = adjointforge;
using Clock = std::chrono::steady_clock;

template<class Make, class Prepare = void(*)()>
void measure(const char* operation, std::size_t samples, double factor, std::size_t nodes,
             std::size_t budget, Make make, Prepare prepare = [] {}) {
    std::vector<double> times(samples);
    std::size_t peak = 0;
    for (auto& time : times) {
        prepare();
        const auto initial = heap::current.load();
        heap::peak.store(initial);
        const auto start = Clock::now();
        const auto f = make();
        const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
        time = elapsed.count();
        peak = (std::max)(peak, heap::peak.load() - initial);
        if (f.nodeCount() != nodes || f.inputCount() != 2 || f.outputCount() != 3)
            throw std::runtime_error("Graph preparation shape mismatch");
        auto w = f.createWorkspace();
        w.setInputs({2, 5});
        f.forward(w);
        f.reverse(w);
        if (w.value(0) != factor*2 || w.value(1) != 0 || !std::signbit(w.value(1)) ||
            w.value(2) != factor*2 || w.gradient(0) != factor || w.gradient(1) != 0)
            throw std::runtime_error("Graph preparation result mismatch");
    }
    std::sort(times.begin(), times.end());
    std::cout << operation << ' ' << nodes << ' ' << peak << ' ' << std::fixed
              << std::setprecision(3) << times[samples/2] << '\n';
    // The smoke test checks storage only. Timing varies across machines.
    if (samples == 1 && peak > budget + 16384)
        throw std::runtime_error("Graph preparation exceeded its heap budget");
}

constexpr std::size_t blockSteps = 256;

af::Function projectionBlock() {
    af::Recorder r;
    const auto x = r.input(), scale = r.input();
    auto y = r.input();
    for (std::size_t i = 0; i < blockSteps; ++i) y += x * scale;
    return r.finalize(y);
}

enum class Layout { original, ordered, interleaved };

struct Recording {
    af::Recorder recorder;
    af::Scalar x, y;

    Recording(std::size_t steps, bool reserve, const af::Function* block = nullptr,
              Layout layout = Layout::original) {
        if (reserve) recorder.reserveNodes(2*steps + (layout == Layout::original ? 5 : 6));
        x = recorder.input();
        if (layout == Layout::ordered) (void)recorder.input();
        const auto scale = recorder.constant(0.5) * recorder.constant(2.0);
        y = x;
        if (block) {
            for (std::size_t i = 0; i < steps; i += blockSteps)
                y = recorder.call(*block, {x, scale, y})[0];
        } else {
            for (std::size_t i = 0; i < steps; ++i) y += x * scale;
        }
        if (layout != Layout::ordered) (void)recorder.input(); // Unused input
    }

    af::Function snapshot() const { return recorder.finalize({y, -0.0, y}); }
};

void record(std::size_t steps, std::size_t samples, bool reserve, const af::Function* block = nullptr) {
    const std::size_t nodes = 2*steps + 5;
    std::vector<double> times(samples);
    std::size_t peak = 0;
    for (auto& time : times) {
        const auto initial = heap::current.load();
        heap::peak.store(initial);
        const auto start = Clock::now();
        const Recording model(steps, reserve, block);
        const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
        time = elapsed.count();
        const auto bytes = heap::peak.load() - initial;
        peak = (std::max)(peak, bytes);
        const auto f = model.snapshot();
        if (model.recorder.nodeCount() != nodes || model.recorder.nodeCapacity() < nodes ||
            f.nodeCount() != nodes+1) throw std::runtime_error("Incorrect recording size");
        auto w = f.createWorkspace();
        w.setInputs({2,5});
        f.forward(w);
        f.reverse(w);
        const auto factor = static_cast<double>(steps + 1);
        if (w.value() != factor*2 || w.gradient(0) != factor || w.gradient(1) != 0)
            throw std::runtime_error("Incorrect recorded function");
        if (block && samples == 1 && af::serialize(f) != af::serialize(Recording(steps, true).snapshot()))
            throw std::runtime_error("Composed graph differs from direct recording");
        if (reserve && bytes > model.recorder.nodeCapacity()*sizeof(af::detail::Node) + 16384)
            throw std::runtime_error("Unexpected recording reallocation");
    }
    std::sort(times.begin(), times.end());
    const auto* name = block ? "Composed " : (reserve ? "Reserved " : "Record ");
    std::cout << name << nodes << ' ' << peak << ' '
              << std::fixed << std::setprecision(3) << times[samples/2] << '\n';
}

void save(const af::Function& f, std::size_t samples, const std::vector<std::uint8_t>& reference,
          bool reuse) {
    std::vector<double> times(samples);
    std::vector<std::uint8_t> buffer(reuse ? af::serializedSize(f) : 0, 0xff);
    std::size_t peak = 0;
    for (auto& time : times) {
        const auto initial = heap::current.load();
        heap::peak.store(initial);
        const auto start = Clock::now();
        if (reuse) {
            if (af::serializeInto(f, buffer.data(), buffer.size()) != buffer.size())
                throw std::runtime_error("Incorrect archive size");
        } else {
            buffer = af::serialize(f);
        }
        const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
        time = elapsed.count();
        peak = (std::max)(peak, heap::peak.load() - initial);
        if (buffer != reference) throw std::runtime_error("Graph archive mismatch");
        if (!reuse) std::vector<std::uint8_t>().swap(buffer);
    }
    std::sort(times.begin(), times.end());
    std::cout << (reuse ? "SaveInto " : "Save ") << f.nodeCount() << ' ' << peak << ' ' << std::fixed
              << std::setprecision(3) << times[samples/2] << '\n';
    if ((reuse && peak) || (samples == 1 && peak > reference.size() + 16384))
        throw std::runtime_error("Graph archive exceeded its heap budget");
}

void schedule(const af::Function& f, std::size_t samples, double factor) {
    std::vector<double> times(samples);
    std::size_t peak = 0;
    for (auto& time : times) {
        const auto initial = heap::current.load();
        heap::peak.store(initial);
        const auto start = Clock::now();
        const af::ValuePlan plan(f);
        const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
        time = elapsed.count();
        peak = (std::max)(peak, heap::peak.load() - initial);
        if (plan.mappingBytes() != f.nodeCount() || plan.workspaceBytes() != 4*sizeof(double))
            throw std::runtime_error("Incorrect compact schedule");
        auto w = plan.createJvpWorkspace();
        std::vector<double> values(3), changes(3);
        plan.evaluateJvp(w, {2,5}, {1,-1}, values, changes);
        if (values[0] != factor*2 || !std::signbit(values[1]) || values[2] != values[0] ||
            changes[0] != factor || changes[1] != 0 || changes[2] != factor)
            throw std::runtime_error("Incorrect compact replay");
    }
    std::sort(times.begin(), times.end());
    std::cout << "Schedule " << f.nodeCount() << ' ' << peak << ' ' << std::fixed
              << std::setprecision(3) << times[samples/2] << '\n';
    if (samples == 1 && peak > f.nodeCount() + 16384)
        throw std::runtime_error("Unexpected temporary schedule storage");
}

void repeated(std::size_t steps, std::size_t samples) {
    const double factor = static_cast<double>(steps + 1);
    const Recording model(steps, true);
    const std::size_t nodes = model.recorder.nodeCount() + 1;
    measure("Snapshot", samples, factor, nodes, 28*nodes, [&] { return model.snapshot(); });
    measure("Prefix", samples, 1, 3, 512, [&] {
        return model.recorder.finalize({model.x, -0.0, model.x});
    });
    const auto f = model.snapshot();
    schedule(f, samples, factor);
    const auto archive = af::serialize(f);
    save(f, samples, archive, false);
    save(f, samples, archive, true);
    measure("Load", samples, factor, nodes, 24*nodes, [&] { return af::deserialize(archive); });
    measure("Optimize", samples, factor, steps + 5, 17*nodes, [&] { return af::optimize(f); });
}

void unique(std::size_t steps, std::size_t samples) {
    af::Recorder r;
    const auto x = r.input();
    (void)r.input();
    auto y = x;
    for (std::size_t i = 0; i < steps; ++i) y += x;
    const auto f = r.finalize({y, -0.0, y});
    measure("Unique", samples, static_cast<double>(steps + 1), steps + 3, 29*f.nodeCount(),
            [&] { return af::optimize(f); });
}

void constants(std::size_t steps, std::size_t samples) {
    af::Recorder r;
    const auto x = r.input();
    (void)r.input();
    const auto one = r.constant(1);
    auto scale = one;
    for (std::size_t i = 0; i < steps; ++i) scale += one;
    const auto y = x * scale;
    const auto f = r.finalize({y, -0.0, y});
    measure("Constants", samples, static_cast<double>(steps + 1), 5, 19*f.nodeCount(),
            [&] { return af::optimize(f); });
}

void transfer(std::size_t steps, std::size_t samples, const af::Function& block) {
    std::cout << "Recording transfer, steps " << steps << ", samples " << samples
              << "\nOperation ResultNodes PeakAdditionalBytes MedianMs\n";
    const auto nodes = 2*steps + 6;
    const auto factor = static_cast<double>(steps + 1);
    std::optional<Recording> model;
    for (auto layout : {Layout::ordered, Layout::interleaved}) {
        const bool ordered = layout == Layout::ordered;
        measure(ordered ? "Ordered" : "Interleaved", samples, factor, nodes,
                ordered ? 0 : 4*nodes, [&] {
                    return model->recorder.finalizeAndReset({model->y, -0.0, model->y});
                }, [&] {
                    // Recording and reservation take place outside the measurement.
                    model.emplace(steps, true, &block, layout);
                });
        if (model->recorder.nodeCount()) throw std::runtime_error("Recorder was not reset");
    }
}

// Compare identical cash flows with and without an unused parameter.
// Every observed balance depends on the opening value and the rate.
void sparsePlanning(std::size_t steps, std::size_t samples, bool unused) {
    af::Recorder r;
    r.reserveNodes(2*steps + 3);
    const auto x = r.input(), rate = r.input();
    if (unused) (void)r.input();
    auto balance = x;
    std::vector<af::Scalar> outputs;
    constexpr std::size_t rows = 8;
    for (std::size_t i = 1; i <= steps; ++i) {
        balance += x*rate;
        if (i%(steps/rows) == 0) outputs.push_back(balance);
    }
    const auto f = r.finalizeAndReset(outputs);
    std::vector<double> times(samples), prices(rows), entries(2*rows), point{2,0.5};
    if (unused) point.push_back(1);
    std::size_t peak = 0;
    for (auto& time : times) {
        const auto initial = heap::current.load();
        heap::peak.store(initial);
        const auto start = Clock::now();
        const af::SparseJacobian sparse(f);
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        time = elapsed.count();
        peak = (std::max)(peak, heap::peak.load() - initial);
        if (sparse.sweeps() != rows || sparse.nonzeros() != entries.size())
            throw std::runtime_error("Incorrect sparse plan shape");
        auto w = sparse.createWorkspace();
        sparse.evaluate(w, point, prices, entries);
        for (std::size_t i = 0; i < rows; ++i) {
            const auto t = static_cast<double>((i+1)*(steps/rows));
            if (sparse.rowOffsets()[i] != 2*i || sparse.columnIndices()[2*i] != 0 ||
                sparse.columnIndices()[2*i+1] != 1 || prices[i] != 2+t ||
                entries[2*i] != 1+0.5*t || entries[2*i+1] != 2*t)
                throw std::runtime_error("Incorrect sparse plan replay");
        }
    }
    std::sort(times.begin(), times.end());
    std::cout << (unused ? "Unused " : "Complete ") << f.nodeCount() << ' ' << peak << ' '
              << std::fixed << std::setprecision(2) << times[samples/2] << '\n';
    if (samples == 1 && peak > 2*f.nodeCount() + 16384)
        throw std::runtime_error("Sparse planning exceeded its heap budget");
}

void run(bool smoke) {
    const std::size_t samples = smoke ? 1 : 7;
    const std::size_t steps = smoke ? 8192 : 262144;
    std::cout << "Graph preparation, steps " << steps << ", samples " << samples
              << "\nOperation ResultNodes PeakAdditionalBytes MedianMs\n";
    record(steps, samples, false);
    record(steps, samples, true);
    const auto block = projectionBlock();
    record(steps, samples, true, &block);
    repeated(steps, samples);
    unique(steps, samples);
    constants(steps, samples);
    transfer(steps, samples, block);
    std::cout << "Sparse planning, steps " << steps << ", samples " << samples
              << "\nLayout Nodes PeakAdditionalBytes MedianUs\n";
    sparsePlanning(steps, samples, false);
    sparsePlanning(steps, samples, true);
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::cerr << "Usage: adjointforge_preparation_benchmark [--smoke]\n";
        return 2;
    }
    run(smoke);
}
