#include <adjointforge/adjointforge.hpp>
#include <adjointforge/sparse.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;
using Index = std::size_t;
constexpr double week = 1.0 / 52.0;
constexpr double strike = 0.025;

double maturity(Index i) { return static_cast<double>(i + 1) * week; }

// A strip of one-week floating payments less fixed interest, paid in arrears.
// Neighboring contracts share a discount factor and exactly one input rate.
af::Function strip(Index count) {
    af::Recorder recorder;
    std::vector<af::Scalar> rates, discounts, prices;
    for (Index i = 0; i <= count; ++i) rates.push_back(recorder.input());
    for (Index i = 0; i <= count; ++i)
        discounts.push_back(exp(-maturity(i) * rates[i]));
    for (Index i = 0; i < count; ++i)
        prices.push_back(discounts[i] - (1.0 + strike * week) * discounts[i+1]);
    return recorder.finalize(prices);
}

void checkLayout(const af::SparseJacobian& plan, Index count) {
    const auto& offsets = plan.rowOffsets();
    const auto& columns = plan.columnIndices();
    if (offsets.size() != count + 1 || columns.size() != 2 * count ||
        plan.nonzeros() != columns.size() || offsets.back() != columns.size())
        throw std::runtime_error("Wrong sparse Jacobian dimensions");
    for (Index i = 0; i < count; ++i) {
        if (offsets[i] != 2*i || columns[2*i] != i || columns[2*i+1] != i+1)
            throw std::runtime_error("Unexpected curve dependencies");
    }
    // A path needs two colors. A different greedy ordering can use three.
    if (plan.sweeps() < 2 || plan.sweeps() > 3)
        throw std::runtime_error("Unexpected reverse sweep count");
}

void check(double got, double expected) {
    if (!(std::abs(got - expected) <= 1e-12 * (1.0 + std::abs(expected))))
        throw std::runtime_error("Curve sensitivity mismatch");
}

void validate(const Buffer& rates, const Buffer& densePrices, const Buffer& matrix,
              const Buffer& sparsePrices, const Buffer& entries) {
    for (Index i = 0; i < densePrices.size(); ++i) {
        const double t = maturity(i), u = maturity(i+1);
        const double a = t * rates[i], b = u * rates[i+1];
        // Independently form the forward interest amount before discounting.
        const double price = std::exp(-b) * (std::expm1(b-a) - strike * week);
        const double left = -t * std::exp(-a);
        const double right = u * (1.0 + strike * week) * std::exp(-b);
        check(densePrices[i], price);
        check(sparsePrices[i], price);
        check(entries[2*i], left);
        check(entries[2*i+1], right);
        for (Index j = 0; j < rates.size(); ++j) {
            const double value = matrix[i*rates.size()+j];
            if (j == i) check(value, left);
            else if (j == i+1) check(value, right);
            else if (value != 0.0) throw std::runtime_error("Unexpected dense nonzero");
        }
    }
}

void benchmark(Index count, Index scenarios, Index samples) {
    const auto f = strip(count);
    const auto start = Clock::now();
    const af::SparseJacobian plan(f);
    const std::chrono::duration<double, std::milli> setup = Clock::now() - start;
    checkLayout(plan, count);
    auto denseWork = f.createWorkspace();
    auto sparseWork = plan.createWorkspace();
    const Index n = f.inputCount();
    Buffer densePrices(count), sparsePrices(count), matrix(count*n), entries(plan.nonzeros());
    std::vector<Buffer> curves(scenarios, Buffer(n));
    for (Index k = 0; k < scenarios; ++k) {
        const double level = -0.015 + 0.045 * static_cast<double>(k) / static_cast<double>(scenarios-1);
        for (Index i = 0; i < n; ++i)
            curves[k][i] = level + 0.001 * maturity(i) + 0.002 * std::sin(maturity(i) + level);
    }
    const auto dense = [&](const Buffer& rates) {
        denseWork.setInputs(rates);
        f.forward(denseWork);
        f.jacobian(denseWork, matrix);
        for (Index i = 0; i < count; ++i) densePrices[i] = denseWork.value(i);
    };
    const auto sparse = [&](const Buffer& rates) {
        plan.evaluate(sparseWork, rates, sparsePrices, entries);
    };
    for (const auto& rates : curves) {
        for (auto v : {&densePrices, &sparsePrices, &matrix, &entries})
            std::fill(v->begin(), v->end(), std::numeric_limits<double>::quiet_NaN());
        dense(rates);
        sparse(rates);
        validate(rates, densePrices, matrix, sparsePrices, entries);
    }

    const auto& offsets = plan.rowOffsets();
    const auto& columns = plan.columnIndices();
    const auto indices = static_cast<std::uint64_t>(offsets.size()) * sizeof(offsets[0]) +
                         static_cast<std::uint64_t>(columns.size()) * sizeof(columns[0]);
    std::cout << "Weekly contracts " << count << ", rates " << n << ", nonzeros "
              << entries.size() << ", scenarios " << scenarios << ", samples " << samples
              << "\nSparse preparation (ms) " << setup.count()
              << "\nDense derivative bytes " << matrix.size() * sizeof(double)
              << "\nSparse derivative bytes " << entries.size() * sizeof(double)
              << "\nShared CSR index bytes " << indices
              << "\nRunner    Reverse sweeps    us/curve    Checksum\n";

    Buffer denseTimes(samples), sparseTimes(samples);
    double denseSum = 0, sparseSum = 0;
    for (Index pass = 0; pass < samples; ++pass) {
        const auto measure = [&](auto run, const Buffer& prices, const Buffer& data,
                                 Index stride, double& checksum) {
            const auto begin = Clock::now();
            for (Index k = 0; k < scenarios; ++k) {
                run(curves[k]);
                const Index row = (17*k + 23*pass) % count;
                checksum += prices[row] + data[row*stride] + 0.5 * data[row*stride+1];
            }
            const std::chrono::duration<double, std::micro> elapsed = Clock::now() - begin;
            return elapsed.count() / static_cast<double>(scenarios);
        };
        // Dense row i starts at i*n, with the first nonzero in column i.
        const auto timeDense = [&] {
            denseTimes[pass] = measure(dense, densePrices, matrix, n+1, denseSum);
        };
        const auto timeSparse = [&] {
            sparseTimes[pass] = measure(sparse, sparsePrices, entries, 2, sparseSum);
        };
        if (pass % 2) { timeSparse(); timeDense(); }
        else { timeDense(); timeSparse(); }
    }
    check(sparseSum, denseSum);
    const auto report = [&](const char* name, Index sweeps, Buffer& times, double checksum) {
        std::sort(times.begin(), times.end());
        std::cout << std::left << std::setw(10) << name << std::right << std::setw(14) << sweeps
                  << std::fixed << std::setprecision(2) << std::setw(12) << times[samples / 2]
                  << "    " << std::setprecision(10) << checksum << '\n';
    };
    report("Dense", count, denseTimes, denseSum);
    report("Sparse", plan.sweeps(), sparseTimes, sparseSum);
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) return 2;
    benchmark(smoke ? 19 : 1024, smoke ? 2 : 16, smoke ? 1 : 7);
}
