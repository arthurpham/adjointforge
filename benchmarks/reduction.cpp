#include <adjointforge/reduction.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Vec = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr Size dates = 16, terms = 6, shared = dates*terms, inputs = shared+dates;
constexpr Size reports = 1+dates, groups = 8, chunk = 32;

af::Function projection() {
    af::Recorder recorder;
    std::array<af::Scalar, shared> c;
    for (auto& coefficient : c) coefficient = recorder.input();
    std::vector<af::Scalar> outputs(reports);
    for (Size d = 0; d < dates; ++d) {
        const auto z = recorder.input();
        auto value = c[(d+1)*terms-1];
        for (Size j = terms-1; j > 0; --j) value = value*z + c[d*terms+j-1];
        outputs[1+d] = value;
        outputs[0] += af::select(value > 0, value, 0.0);
    }
    return recorder.finalize(outputs);
}

// Bounded binary fractions make the independent power-series check exact.
void sample(Size i, double* dest) {
    for (Size d = 0; d < dates; ++d) {
        auto x = static_cast<std::uint32_t>(i*dates+d);
        x = (x ^ (x >> 12)) * 0x9e3779b9u;
        dest[d] = static_cast<double>(x >> 28) / 8.0 - 1.0;
    }
}

struct Result {
    Vec y = Vec(reports), gradient = Vec(shared);
    void add(const Result& other) {
        for (Size j = 0; j < y.size(); ++j) y[j] += other.y[j];
        for (Size j = 0; j < shared; ++j) gradient[j] += other.gradient[j];
    }
    void reset() {
        std::fill(y.begin(), y.end(), 0.0);
        std::fill(gradient.begin(), gradient.end(), 0.0);
    }
    void verify(const Result& reference) const {
        if (y != reference.y || gradient != reference.gradient)
            throw std::runtime_error("Reduction mismatch");
    }
};

Result direct(Size rows, const Vec& c) {
    Result out;
    for (Size i = 0; i < rows; ++i) {
        double z[dates];
        sample(i, z);
        for (Size d = 0; d < dates; ++d) {
            double power = 1, value = 0;
            for (Size j = 0; j < terms; ++j) {
                value += c[d*terms+j]*power;
                power *= z[d];
            }
            out.y[1+d] += value;
            if (value <= 0.0) continue;
            out.y[0] += value;
            power = 1;
            for (Size j = 0; j < terms; ++j) {
                out.gradient[d*terms+j] += power;
                power *= z[d];
            }
        }
    }
    return out;
}

// A bounded baseline. Reuse 32 rows, including the replicated prefix,
// complete gradient rows and the same ordered reduction of group totals.
struct Tiled {
    const af::Accelerator& plan;
    af::BatchWorkspace w;
    Vec x = Vec(chunk*inputs), y = Vec(chunk*reports), g = Vec(chunk*inputs);
    Result partial;

    explicit Tiled(const af::Accelerator& a) : plan(a), w(a.createWorkspace()) {}
    std::uint64_t bytes() const {
        return plan.workspaceBytes() + sizeof(double)*(x.size()+y.size()+g.size()+reports+shared);
    }
    void run(Size rows, const Vec& c, Result& out) {
        out.reset();
        for (Size group = 0; group < groups; ++group) {
            partial.reset();
            const auto stop = rows*(group+1)/groups;
            for (Size i = rows*group/groups; i < stop; i += chunk) {
                const auto n = (std::min)(chunk, stop-i);
                for (Size j = 0; j < n; ++j) {
                    auto* row = x.data()+j*inputs;
                    std::copy(c.begin(), c.end(), row);
                    sample(i+j, row+shared);
                }
                plan.evaluate(w, {n, {x.data(), n*inputs}, {y.data(), n*reports}}, {g.data(), n*inputs});
                for (Size j = 0; j < n; ++j) {
                    for (Size k = 0; k < reports; ++k) partial.y[k] += y[j*reports+k];
                    for (Size k = 0; k < shared; ++k) partial.gradient[k] += g[j*inputs+k];
                }
            }
            out.add(partial);
        }
    }
};

void run(af::LoopReducer& reducer, Size rows, const Vec& c, Result& out) {
    reducer.reduceGenerated(rows, {c.data(), c.size()},
        [](Size first, Size n, af::BufferView tile) {
            for (Size j = 0; j < n; ++j) sample(first+j, tile.data+j*dates);
        }, {{out.y.data(), out.y.size()}, {out.gradient.data(), out.gradient.size()}});
}
} // namespace

int main(int argc, char** argv) try {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) throw std::invalid_argument("Expected no arguments or --smoke");
    const Size rows = smoke ? 515 : 32768, samples = smoke ? 1 : 7;
    const af::Accelerator plan(projection(), af::Backend::automatic, af::Compilation::jit);
    Vec c(shared);
    for (Size k = 0; k < shared; ++k) c[k] = (static_cast<double>((k*31)%41)-20)/32;
    const auto reference = direct(rows, c);
    Tiled tiled(plan);
    af::LoopReducer serial(plan, shared, {groups, 1, 0}), pool(plan, shared, {groups, 4, 0});
    Result out;
    std::array<Vec, 3> times;
    for (Size cycle = 0; cycle <= samples; ++cycle) {
        for (Size i = 0; i < times.size(); ++i) {
            const auto k = (cycle+i)%times.size();
            const auto start = Clock::now();
            if (k == 0) tiled.run(rows, c, out);
            else run(k == 1 ? serial : pool, rows, c, out);
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
            out.verify(reference);
            if (cycle) times[k].push_back(ms);
        }
    }
    std::cout << "Loop reduction, " << af::backendName(plan.backend())
              << (plan.compiled() ? " JIT" : " interpreted") << ", rows " << rows
              << ", groups " << groups << ", samples " << samples << '\n'
              << "Method Workspace_bytes Median_ms Total\n";
    const char* names[] = {"Tiled", "Reduced", "Reduced4"};
    const std::uint64_t bytes[] = {tiled.bytes(), serial.workspaceBytes(), pool.workspaceBytes()};
    for (Size k = 0; k < times.size(); ++k) {
        auto& t = times[k];
        std::sort(t.begin(), t.end());
        std::cout << names[k] << " " << bytes[k] << " " << std::fixed << std::setprecision(6)
                  << t[samples/2] << " " << reference.y.front() << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
