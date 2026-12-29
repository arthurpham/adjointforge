#include <adjointforge/parallel.hpp>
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
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Index = std::size_t;
using Clock = std::chrono::steady_clock;

struct Book {
    Index issuers, bonds, years;
    Index maturity(Index issuer, Index bond) const {
        return 1 + (13*issuer + 7*bond) % years;
    }
    double coupon(Index issuer, Index bond) const {
        return 1.0 + 0.125 * static_cast<double>((11*issuer + 5*bond) % 57);
    }
};

// One independent zero curve per issuer. Reuse annual discount factors and
// coupon annuities across all bonds priced from the same curve.
af::Function record(const Book& book) {
    af::Recorder r;
    std::vector<af::Scalar> rates, prices;
    for (Index i = 0; i < book.issuers * book.years; ++i) rates.push_back(r.input());
    for (Index i = 0; i < book.issuers; ++i) {
        std::vector<af::Scalar> discounts, annuities;
        af::Scalar annuity = 0.0;
        for (Index year = 1; year <= book.years; ++year) {
            const auto& rate = rates[i*book.years + year-1];
            discounts.push_back(exp(-static_cast<double>(year) * rate));
            annuity += discounts.back();
            annuities.push_back(annuity);
        }
        for (Index j = 0; j < book.bonds; ++j) {
            const Index last = book.maturity(i, j) - 1;
            prices.push_back(100.0 * discounts[last] + book.coupon(i, j) * annuities[last]);
        }
    }
    return r.finalize(prices);
}

void checkLayout(const Book& book, const af::SparseJacobian& plan) {
    const auto& offsets = plan.rowOffsets();
    const auto& columns = plan.columnIndices();
    // Every bond of one issuer uses year one. Distinct issuers share no inputs.
    if (plan.sweeps() != book.bonds || offsets.size() != book.issuers * book.bonds + 1 ||
        offsets.front() != 0 || columns.size() != plan.nonzeros())
        throw std::runtime_error("Unexpected issuer sweep count or CSR dimensions");
    Index entry = 0, row = 0;
    for (Index i = 0; i < book.issuers; ++i) {
        for (Index j = 0; j < book.bonds; ++j) {
            for (Index k = 0; k < book.maturity(i, j); ++k) {
                if (columns.at(entry++) != i*book.years + k)
                    throw std::runtime_error("Incorrect zero-rate column");
            }
            if (offsets[++row] != entry) throw std::runtime_error("Incorrect bond row offset");
        }
    }
    if (entry != columns.size()) throw std::runtime_error("Trailing sparse Jacobian entries");
}

struct Scenario {
    Buffer rates, prices, entries;
};

Scenario reference(const Book& book, Index scenario) {
    Scenario s;
    const double level = -0.015 + 0.006 * static_cast<double>(scenario);
    for (Index i = 0; i < book.issuers; ++i) {
        const double spread = 0.0002 * static_cast<double>((37*i) % 101);
        for (Index year = 1; year <= book.years; ++year) {
            const double t = static_cast<double>(year);
            s.rates.push_back(level + spread + 0.018 * (1.0 - std::exp(-t/8.0)));
        }
        // Discount each payment independently and differentiate its own rate.
        for (Index j = 0; j < book.bonds; ++j) {
            const Index last = book.maturity(i, j);
            double price = 0.0;
            for (Index year = 1; year <= last; ++year) {
                const double t = static_cast<double>(year);
                const double cash = book.coupon(i, j) + (year == last ? 100.0 : 0.0);
                const double pv = cash * std::exp(-t * s.rates[i*book.years + year-1]);
                price += pv;
                s.entries.push_back(-t * pv);
            }
            s.prices.push_back(price);
        }
    }
    return s;
}

void check(const Buffer& got, const Buffer& expected) {
    if (got.size() != expected.size()) throw std::runtime_error("Incorrect result size");
    for (Index i = 0; i < got.size(); ++i)
        if (!(std::abs(got[i] - expected[i]) <= 1e-12 * (1.0 + std::abs(expected[i]))))
            throw std::runtime_error("Issuer curve mismatch at element " + std::to_string(i));
}

void benchmark(const Book& book, Index scenarios, Index samples) {
    const auto f = record(book);
    const af::SparseJacobian plan(f);
    checkLayout(book, plan);
    std::vector<Scenario> markets;
    for (Index k = 0; k < scenarios; ++k) markets.push_back(reference(book, k));

    std::cout << "Issuers " << book.issuers << ", bonds per issuer " << book.bonds
              << ", years " << book.years << ", nodes " << f.nodeCount()
              << "\nInputs " << f.inputCount() << ", prices " << f.outputCount()
              << ", entries " << plan.nonzeros() << ", sweeps " << plan.sweeps()
              << ", scenarios " << scenarios << ", samples " << samples
              << "\nRunner       Workspace bytes    us/portfolio    Speedup    Checksum\n";
    Buffer prices(f.outputCount()), entries(plan.nonzeros());
    double baseline = 0.0;
    const auto measure = [&](const std::string& name, std::uint64_t bytes, auto evaluate) {
        constexpr double missing = std::numeric_limits<double>::quiet_NaN();
        Buffer timings(samples);
        double checksum = 0.0;
        for (Index pass = 0; pass <= samples; ++pass) {
            double total = 0.0;
            for (Index k = 0; k < scenarios; ++k) {
                const auto& s = markets[k];
                std::fill(prices.begin(), prices.end(), missing);
                std::fill(entries.begin(), entries.end(), missing);
                const auto start = Clock::now();
                evaluate(s.rates);
                const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
                total += elapsed.count();
                check(prices, s.prices);
                check(entries, s.entries);
                if (pass) {
                    const Index row = (97*pass + 43*k) % prices.size();
                    checksum += prices[row] + entries[plan.rowOffsets()[row+1]-1];
                }
            }
            if (pass) timings[pass-1] = total / static_cast<double>(scenarios);
        }
        std::sort(timings.begin(), timings.end());
        const double median = timings[samples/2];
        if (!(median > 0.0)) throw std::runtime_error("Insufficient timer resolution");
        if (baseline == 0.0) baseline = median;
        std::cout << std::left << std::setw(11) << name << std::right << std::setw(17) << bytes
                  << std::fixed << std::setprecision(2) << std::setw(16) << median
                  << std::setw(10) << baseline / median << "x    "
                  << std::setprecision(8) << checksum << '\n';
    };
    {
        auto w = plan.createWorkspace();
        measure("Serial", plan.workspaceBytes(), [&](const Buffer& rates) {
            plan.evaluate(w, rates, prices, entries);
        });
    }
    for (Index workers : {1u, 2u, 4u}) {
        af::ParallelSparseJacobian pool(plan, workers, 1);
        if (pool.workers() != workers) throw std::runtime_error("Unexpected worker count");
        measure("Pool " + std::to_string(workers), pool.workspaceBytes(), [&](const Buffer& rates) {
            pool.evaluate(rates, prices, entries);
        });
    }
}
// Independent accounts report a balance at each observation. Their
// Jacobian has two entries per row regardless of the projection length.
void projection(bool smoke) {
    constexpr Index accounts = 8, observations = 9;
    constexpr double growth = 1.0 + 1.0/65536;
    const Index days = smoke ? 32 : 1024, samples = smoke ? 1 : 7;
    af::Recorder r;
    r.reserveNodes(2*accounts + 1 + 2*accounts*observations*days);
    std::vector<af::Scalar> balances, deposits, outputs;
    Buffer inputs, expected, partials;
    for (Index i = 0; i < accounts; ++i) {
        balances.push_back(r.input());
        deposits.push_back(r.input());
        inputs.push_back(1000 + 50*static_cast<double>(i));
        inputs.push_back(0.25 + 0.125*static_cast<double>(i));
    }
    const auto factor = r.constant(growth);
    for (Index i = 0; i < accounts; ++i) {
        auto y = balances[i];
        for (Index k = 1; k <= observations; ++k) {
            for (Index j = 0; j < days; ++j) y = y*factor + deposits[i];
            outputs.push_back(y);
            const auto time = static_cast<double>(k*days);
            const auto principal = std::pow(growth, time);
            const auto annuity = std::expm1(time*std::log(growth))/(growth-1.0);
            expected.push_back(inputs[2*i]*principal + inputs[2*i+1]*annuity);
            partials.push_back(principal);
            partials.push_back(annuity);
        }
    }

    const auto f = r.finalizeAndReset(outputs);
    const af::SparseJacobian plan(f);
    const af::CheckpointPlan compact(f);
    if (plan.sweeps() != observations || plan.nonzeros() != partials.size())
        throw std::runtime_error("Incorrect sparse projection shape");
    for (Index i = 0; i < outputs.size(); ++i)
        if (plan.rowOffsets()[i] != 2*i || plan.columnIndices()[2*i] != 2*(i/observations) ||
            plan.columnIndices()[2*i+1] != 2*(i/observations)+1)
            throw std::runtime_error("Incorrect sparse projection pattern");

    std::cout << "Sparse projection, accounts " << accounts << ", observations " << observations
              << ", days per period " << days << ", samples " << samples
              << "\nNodes " << f.nodeCount() << ", entries " << plan.nonzeros()
              << ", sweeps " << plan.sweeps() << ", shared map " << compact.mappingBytes()
              << "\nSlots " << compact.valuePlan().workspaceBytes()/sizeof(double)
              << ", blocks " << compact.blockCount() << ", block size " << compact.blockSize()
              << "\nMode Workers WorkspaceBytes MedianUs\n";
    Buffer values(expected.size()), entries(partials.size());
    const auto measure = [&](const char* name, Index count, std::uint64_t bytes, auto run) {
        Buffer times(samples);
        for (Index k = 0; k <= samples; ++k) {
            const auto missing = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), missing);
            std::fill(entries.begin(), entries.end(), missing);
            const auto start = Clock::now();
            run();
            const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
            if (k) times[k-1] = elapsed.count();
            check(values, expected);
            check(entries, partials);
        }
        std::sort(times.begin(), times.end());
        std::cout << name << ' ' << count << ' ' << bytes << ' ' << std::fixed
                  << std::setprecision(2) << times[samples/2] << '\n';
    };
    {
        auto w = plan.createWorkspace();
        measure("Ordinary", 1, plan.workspaceBytes(), [&] { plan.evaluate(w, inputs, values, entries); });
    }
    {
        auto w = compact.createWorkspace();
        measure("Checkpoint", 1, compact.workspaceBytes(),
                [&] { plan.evaluate(w, inputs, values, entries); });
    }
    {
        af::ParallelSparseJacobian full(plan, 4);
        measure("Ordinary", 4, full.workspaceBytes(), [&] { full.evaluate(inputs, values, entries); });
    }
    af::ParallelSparseJacobian pool(plan, compact, 4);
    measure("Checkpoint", 4, pool.workspaceBytes(), [&] { pool.evaluate(inputs, values, entries); });
    if (compact.mappingBytes() + pool.workspaceBytes() >= 5*f.nodeCount()*sizeof(double))
        throw std::runtime_error("Unexpected sparse projection storage");
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) return 2;
    if (smoke) benchmark({8, 33, 8}, 2, 1);
    else benchmark({128, 49, 20}, 8, 7);
    projection(smoke);
}
