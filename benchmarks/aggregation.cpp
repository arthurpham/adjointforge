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
constexpr Size dates = 12, bins = 41, fields = 5+bins, shared = 3*dates, inputs = shared+dates;
constexpr Size reports = 1+dates*fields, compact = 1+2*dates, groups = 8, chunk = 32;

Vec thresholds() {
    Vec levels(bins);
    for (Size i = 0; i < bins; ++i) levels[i] = (static_cast<double>(i)-20)/8;
    return levels;
}

af::Function projection(bool expanded, const Vec& levels) {
    af::Recorder r;
    std::array<af::Scalar, shared> c;
    for (auto& coefficient : c) coefficient = r.input();
    std::vector<af::Scalar> outputs(1);
    for (Size d = 0; d < dates; ++d) {
        const auto z = r.input();
        const auto pv = c[3*d] + c[3*d+1]*z;
        const auto df = c[3*d+2] - z/16.0;
        const auto positive = af::select(pv > 0.0, pv, 0.0);
        outputs[0] += df*positive;
        outputs.push_back(pv);
        if (!expanded) {
            outputs.push_back(df);
            continue;
        }
        const auto discounted = df*pv;
        outputs.push_back(positive);
        outputs.push_back(pv*pv);
        outputs.push_back(discounted);
        outputs.push_back(discounted*discounted);
        for (double level : levels) outputs.push_back(af::select(pv <= level, 1.0, 0.0));
    }
    return r.finalize(outputs);
}

af::Aggregation layout(const Vec& levels) {
    af::Aggregation f;
    f.addSum(0);
    for (Size d = 0; d < dates; ++d) {
        const Size pv = 1+2*d, df = pv+1;
        f.addSum(pv);
        f.addPositivePart(pv);
        f.addSquare(pv);
        f.addProduct(pv, df);
        f.addSquaredProduct(pv, df);
        f.addCumulativeCounts(pv, levels);
    }
    return f;
}

void sample(Size i, double* dest) {
    for (Size d = 0; d < dates; ++d) {
        const auto x = static_cast<std::uint32_t>(i*dates+d);
        dest[d] = static_cast<double>(((x ^ (x >> 12)) * 0x9e3779b9u) >> 27)/8 - 2;
    }
}

struct Result {
    std::array<double, reports> sums{};
    std::array<double, shared> gradients{};
    void verify(const Result& expected) const {
        if (sums != expected.sums || gradients != expected.gradients)
            throw std::runtime_error("Incorrect exposure statistics or derivatives");
    }
};

// Binary fractions keep sums exact. Check all thresholds individually and
// differentiate the discounted positive exposure analytically.
Result direct(Size rows, const Vec& c, const Vec& levels) {
    Result out;
    for (Size i = 0; i < rows; ++i) {
        double z[dates];
        sample(i, z);
        for (Size d = 0; d < dates; ++d) {
            const double pv = c[3*d] + c[3*d+1]*z[d], df = c[3*d+2] - z[d]/16;
            auto* s = out.sums.data()+1+d*fields;
            s[0] += pv;
            if (pv > 0.0) {
                out.sums[0] += pv*df;
                s[1] += pv;
                out.gradients[3*d] += df;
                out.gradients[3*d+1] += z[d]*df;
                out.gradients[3*d+2] += pv;
            }
            s[2] += pv*pv;
            s[3] += df*pv;
            s[4] += df*df*pv*pv;
            for (Size j = 0; j < bins; ++j) s[5+j] += pv <= levels[j] ? 1 : 0;
        }
    }
    return out;
}

// Hand-written compact baseline using one bin update per mark.
struct Manual {
    const af::Accelerator& plan;
    const Vec& levels;
    af::BatchWorkspace w;
    Vec x = Vec(chunk*inputs), y = Vec(chunk*compact), g = Vec(chunk*inputs);

    Manual(const af::Accelerator& a, const Vec& grid) : plan(a), levels(grid), w(a.createWorkspace()) {}
    std::uint64_t bytes() const {
        return plan.workspaceBytes() + sizeof(double)*(x.size()+y.size()+g.size()+reports+shared);
    }

    void run(Size rows, const Vec& c, Result& out) {
        out = {};
        for (Size group = 0; group < groups; ++group) {
            Result partial;
            const auto stop = rows*(group+1)/groups;
            for (Size i = rows*group/groups; i < stop; i += chunk) {
                const auto n = (std::min)(chunk, stop-i);
                for (Size j = 0; j < n; ++j) {
                    auto* row = x.data()+j*inputs;
                    std::copy(c.begin(), c.end(), row);
                    sample(i+j, row+shared);
                }
                plan.evaluate(w, {n, {x.data(), n*inputs}, {y.data(), n*compact}}, {g.data(), n*inputs});
                for (Size j = 0; j < n; ++j) {
                    const auto* row = y.data()+j*compact;
                    partial.sums[0] += row[0];
                    for (Size d = 0; d < dates; ++d) {
                        auto* s = partial.sums.data()+1+d*fields;
                        const double pv = row[1+2*d], discounted = pv*row[2+2*d];
                        s[0] += pv;
                        s[1] += (std::max)(0.0, pv);
                        s[2] += pv*pv;
                        s[3] += discounted;
                        s[4] += discounted*discounted;
                        const auto e = std::lower_bound(levels.begin(), levels.end(), pv);
                        if (e != levels.end()) s[5+(e-levels.begin())] += 1;
                    }
                    for (Size k = 0; k < shared; ++k) partial.gradients[k] += g[j*inputs+k];
                }
            }
            for (Size d = 0; d < dates; ++d) {
                auto* counts = partial.sums.data()+1+d*fields+5;
                for (Size k = 1; k < bins; ++k) counts[k] += counts[k-1];
            }
            for (Size k = 0; k < reports; ++k) out.sums[k] += partial.sums[k];
            for (Size k = 0; k < shared; ++k) out.gradients[k] += partial.gradients[k];
        }
    }
};

void run(af::LoopReducer& reducer, Size rows, const Vec& c, Result& out) {
    reducer.reduceGenerated(rows, {c.data(), c.size()},
        [](Size first, Size n, af::BufferView tile) {
            for (Size j = 0; j < n; ++j) sample(first+j, tile.data+j*dates);
        }, {{out.sums.data(), reports}, {out.gradients.data(), shared}});
}
} // namespace

int main(int argc, char** argv) try {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) throw std::invalid_argument("Expected no arguments or --smoke");
    const Size rows = smoke ? 515 : 16384, samples = smoke ? 1 : 7;
    const auto levels = thresholds();
    const auto full = projection(true, levels), small = projection(false, levels);
    const af::Accelerator large(full, af::Backend::automatic, af::Compilation::jit);
    const af::Accelerator plan(small, af::Backend::automatic, af::Compilation::jit);
    Vec c(shared);
    for (Size d = 0; d < dates; ++d) {
        c[3*d] = static_cast<double>(d)/8 - 0.75;
        c[3*d+1] = 0.5 + static_cast<double>(d)/8;
        c[3*d+2] = 1 - static_cast<double>(d)/64;
    }
    const auto reference = direct(rows, c, levels);
    Manual manual(plan, levels);
    af::LoopReducer expanded(large, shared, {groups, 1, 0});
    af::LoopReducer serial(plan, shared, {groups, 1, 0}, layout(levels));
    af::LoopReducer pool(plan, shared, {groups, 4, 0}, layout(levels));
    Result out;
    std::array<Vec, 4> times;
    for (Size cycle = 0; cycle <= samples; ++cycle) {
        for (Size i = 0; i < times.size(); ++i) {
            const auto k = (cycle+i)%times.size();
            const auto start = Clock::now();
            if (k == 0) run(expanded, rows, c, out);
            else if (k == 1) manual.run(rows, c, out);
            else run(k == 2 ? serial : pool, rows, c, out);
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
            out.verify(reference);
            if (cycle) times[k].push_back(ms);
        }
    }
    std::cout << "Compact aggregation, " << af::backendName(plan.backend())
              << ", rows " << rows << ", groups " << groups << ", samples " << samples << '\n'
              << "Method Nodes Outputs Workspace_bytes Code_bytes Median_ms Total\n";
    const char* names[] = {"Expanded", "Manual", "Native", "Native4"};
    const std::uint64_t bytes[] = {expanded.workspaceBytes(), manual.bytes(),
                                    serial.workspaceBytes(), pool.workspaceBytes()};
    for (Size k = 0; k < times.size(); ++k) {
        auto& t = times[k];
        std::sort(t.begin(), t.end());
        const auto& model = k == 0 ? full : small;
        const auto& a = k == 0 ? large : plan;
        std::cout << names[k] << " " << model.nodeCount() << " " << model.outputCount()
                  << " " << bytes[k] << " " << a.codeBytes() << " " << std::fixed
                  << std::setprecision(6) << t[samples/2] << " " << out.sums[0] << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
