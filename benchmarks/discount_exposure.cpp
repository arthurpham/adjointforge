#include <adjointforge/reduction.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr Size dates = 16, coupons = 48, buckets = 4;
constexpr std::array<double, buckets> rates{0.02, 0.025, 0.03, 0.035};
constexpr double strike = 0.94;

double maturity(Size k) { return static_cast<double>(k+1)/12; }
double loading(Size k) { return 0.75 + static_cast<double>(k%5)/8; }

// A deterministic discrete shock per date. Regenerating a tile does
// not depend on the worker, the order of groups or the SIMD width.
Size scenario(Size row, Size date) {
    auto x = static_cast<std::uint32_t>(row*dates + date + 1);
    x = (x ^ (x >> 16))*0x7feb352du;
    x = (x ^ (x >> 15))*0x846ca68bu;
    return x >> 26;
}

double shock(Size s) { return (static_cast<double>(s)-32)/1024; }

void generate(Size first, Size n, af::BufferView tile) {
    for (Size i = 0; i < n; ++i)
        for (Size j = 0; j < dates; ++j)
            tile.data[i*dates+j] = shock(scenario(first+i, j));
}

// The wide book has the same prices but a separate curve parameter
// for every date and payment. Each parameter gets its own adjoint.
Size parameter(Size date, Size coupon, bool wide) {
    return wide ? date*coupons + coupon : coupon%buckets;
}

af::Function model(bool scaled, bool wide) {
    af::Recorder r;
    std::vector<af::Scalar> curve(wide ? dates*coupons : buckets);
    std::array<af::Scalar, dates> shifts;
    for (auto& x : curve) x = r.input();
    for (auto& x : shifts) x = r.input();
    std::vector<af::Scalar> outputs(dates+1, 0.0);
    for (Size j = 0; j < dates; ++j) {
        af::Scalar pv = -strike;
        for (Size k = 0; k < coupons; ++k) {
            const auto y = curve[parameter(j, k, wide)] + shifts[j]*loading(k);
            pv += af::exp(-maturity(k)*y) * (1.0/coupons);
        }
        outputs[j+1] = pv;
        outputs[0] += af::select(pv > 0.0, pv, 0.0);
    }
    outputs[0] /= static_cast<double>(dates);
    if (scaled) {
        // At the base market the price rounds to zero. A large seed
        // and a large slope give a measurable first-bucket derivative.
        const auto arg = -760.0 + (curve[0]-rates[0])*1e30;
        outputs[0] += 1e300*af::exp(arg);
    }
    return r.finalizeAndReset(outputs);
}

struct Result {
    Buffer sums = Buffer(1 + 2*dates);
    Buffer gradient;

    explicit Result(Size columns) : gradient(columns) {}

    af::ReductionResult buffers() {
        return {{sums.data(), sums.size()}, {gradient.data(), gradient.size()}};
    }
    void verify(const Result& expected) const {
        const auto check = [](const Buffer& a, const Buffer& b) {
            for (Size j = 0; j < a.size(); ++j)
                if (!(std::abs(a[j]-b[j]) <= 1e-10*(1.0 + std::abs(b[j]))))
                    throw std::runtime_error("Incorrect exposure or bucket sensitivity");
        };
        check(sums, expected.sums);
        check(gradient, expected.gradient);
    }
};

Result reference(Size paths, bool scaled, bool wide) {
    const auto columns = wide ? coupons : buckets;
    struct Point { double pv = -strike; std::array<double, coupons> delta{}; };
    std::array<Point, 64> table{};
    for (Size s = 0; s < table.size(); ++s) {
        for (Size k = 0; k < coupons; ++k) {
            const auto rate = rates[k%buckets] + shock(s)*loading(k);
            const auto value = std::exp(-maturity(k)*rate)/coupons;
            table[s].pv += value;
            table[s].delta[k%columns] -= maturity(k)*value;
        }
    }
    Result result(wide ? dates*coupons : buckets);
    for (Size i = 0; i < paths; ++i) {
        for (Size j = 0; j < dates; ++j) {
            const auto& point = table[scenario(i, j)];
            result.sums[1+2*j] += point.pv;
            if (point.pv <= 0.0) continue;
            result.sums[2+2*j] += point.pv;
            result.sums[0] += point.pv/dates;
            const Size offset = wide ? j*coupons : 0;
            for (Size k = 0; k < columns; ++k)
                result.gradient[offset+k] += point.delta[k]/dates;
        }
    }
    // Combine the factors in log space to avoid intermediate underflow.
    if (scaled) result.gradient[0] += paths * std::exp(330*std::log(10.0)-760);
    return result;
}
} // namespace

int main(int argc, char** argv) {
    const bool uneven = argc > 1 && std::string_view(argv[1]) == "--uneven";
    int first = uneven ? 2 : 1;
    const bool sweep = argc > first && std::string_view(argv[first]) == "--sweep";
    if (sweep) ++first;
    const bool wide = argc > first && std::string_view(argv[first]) == "--wide";
    if (wide) ++first;
    const bool scaled = argc > first && std::string_view(argv[first]) == "--scaled";
    if (scaled) ++first;
    const bool smoke = argc == first + 1 && std::string_view(argv[first]) == "--smoke";
    if (argc != first && !smoke) return 2;
    const Size paths = smoke ? 137 : 8195, samples = smoke ? 1 : 7, groups = uneven ? 5 : 8;
    const auto f = model(scaled, wide);
    const auto expected = reference(paths, scaled, wide);
    Buffer market(expected.gradient.size());
    for (Size i = 0; i < market.size(); ++i) market[i] = rates[(i%coupons)%buckets];
    af::Aggregation reports;
    reports.addSum(0);
    for (Size j = 1; j <= dates; ++j) {
        reports.addSum(j);
        reports.addPositivePart(j);
    }
    if (wide) std::cout << (scaled ? "Wide scaled discount" : "Wide discount");
    else std::cout << (scaled ? "Scaled discount" : "Discount");
    std::cout << " exposure, groups " << groups << ", paths " << paths
              << ", nodes " << f.nodeCount() << ", samples " << samples << '\n';
    std::cout << "Math Engine Backend Workers Groups Paths Nodes Code_bytes Map_bytes Workspace_bytes Median_ms\n";
    for (const auto math : {af::MathMode::standard, af::MathMode::vectorMath}) {
        const af::Accelerator plan(f, af::Backend::automatic, af::Compilation::jit, math);
        Result serial(market.size());
        for (Size workers = 1; workers <= 4; ++workers) {
            if (!sweep && workers != 1 && workers != 4) continue;
            af::LoopReducer reducer(plan, market.size(), {groups, workers, 0}, reports);
            Result result(market.size());
            Buffer times;
            for (Size i = 0; i <= samples; ++i) {
                const auto start = Clock::now();
                reducer.reduceGenerated(paths, {market.data(), market.size()}, generate, result.buffers());
                const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
                if (i) times.push_back(elapsed);
                result.verify(expected);
                if (workers == 1) serial = result;
                else if (serial.sums != result.sums || serial.gradient != result.gradient)
                    throw std::runtime_error("Worker count changed reduction order");
            }
            std::sort(times.begin(), times.end());
            std::cout << (math == af::MathMode::standard ? "Standard" : "Vector") << ' '
                      << (plan.compiled() ? "JIT" : "interpreted") << ' '
                      << af::backendName(plan.backend()) << ' ' << workers << ' ' << groups << ' '
                      << paths << ' ' << f.nodeCount() << ' ' << plan.codeBytes() << ' '
                      << plan.mappingBytes() << ' ' << reducer.workspaceBytes() << ' '
                      << times[samples/2] << '\n';
        }
    }
}
