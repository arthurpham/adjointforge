#include <adjointforge/parallel.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Size = std::size_t;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;

enum class Case { projection, sums, mixed, coupons, pairs, ladder };

Size paymentCount(Size steps, Case kind) {
    if (kind == Case::pairs) return steps/2;
    return kind == Case::coupons ? steps : 1;
}

af::Function projection(Size steps, Case kind) {
    af::Recorder r;
    if (kind == Case::ladder) {
        r.reserveNodes(1 + 4*steps);
        auto balance = r.input();
        std::vector<af::Scalar> terms;
        terms.reserve(2*steps);
        for (Size k = 0; k < 2*steps; ++k) terms.push_back(r.input());
        for (Size k = 0; k < steps; ++k) balance = balance*terms[2*k] + terms[2*k+1];
        return r.finalizeAndReset(balance);
    }
    const Size count = paymentCount(steps, kind);
    r.reserveNodes(2 + count + 2*steps);
    auto balance = r.input(), growth = r.input();
    std::vector<af::Scalar> payments;
    payments.reserve(count);
    for (Size k = 0; k < count; ++k) payments.push_back(r.input());
    for (Size k = 0; k < steps; ++k) {
        const auto& coupon = payments[kind == Case::pairs ? k/2 : kind == Case::coupons ? k : 0];
        if (kind == Case::sums) balance = balance + growth + coupon;
        else if (kind == Case::mixed && k%2) balance = coupon + growth*balance;
        else balance = balance*growth + coupon;
    }
    return r.finalizeAndReset(balance);
}

struct Scenarios {
    const Size steps, stride;
    Buffer x, y, d;

    Scenarios(Size rows, Size n, Case kind)
        : steps(n), stride(kind == Case::ladder ? 2*n + 1 : 2 + paymentCount(n, kind)),
          x(stride*rows), y(rows), d(stride*rows) {
        constexpr double factors[]{1.0, -1.0, 0.0, -0.0};
        for (Size i = 0; i < rows; ++i) {
            auto* row = x.data() + stride*i;
            row[0] = static_cast<double>(i%16 + 1);
            if (kind == Case::ladder) {
                for (Size k = 0; k < steps; ++k) {
                    row[1+2*k] = 1.0;
                    row[2+2*k] = static_cast<double>((i+k)%8)/16;
                }
                continue;
            }
            if (kind == Case::pairs) {
                row[1] = 1.0;
                for (Size j = 0; j < n/2; ++j)
                    row[2+j] = static_cast<double>((i+j)%8)/16;
                continue;
            }
            row[1] = kind == Case::mixed ? factors[i%4] : 1.0;
            std::fill_n(row + 2, stride - 2, static_cast<double>(i%8)/16);
        }
    }

    // At unit growth the balance is linear in time. Sum the opening
    // balances for the growth derivative. All quantities are exact.
    double verify(Case kind) const {
        const auto n = static_cast<double>(steps);
        double total = 0;
        for (Size i = 0; i < y.size(); ++i) {
            const auto offset = stride*i;
            if (kind == Case::ladder) {
                // With independent unit growth factors each factor's
                // derivative is the opening balance of its own period.
                double balance = x[offset];
                if (d[offset] != 1.0) throw std::runtime_error("Incorrect initial derivative");
                for (Size k = 0; k < steps; ++k) {
                    const auto j = offset + 1 + 2*k;
                    if (d[j] != balance || d[j+1] != 1.0)
                        throw std::runtime_error("Incorrect ladder gradient");
                    balance += x[j+1];
                }
                if (y[i] != balance) throw std::runtime_error("Incorrect ladder balance");
                total += balance;
                continue;
            }
            if (kind == Case::pairs) {
                // Both periods pay the same coupon. Their opening
                // balances sum to twice the opening balance plus one coupon.
                double balance = x[offset], dg = 0.0;
                for (Size k = 0; k < steps/2; ++k) {
                    const auto j = offset + 2 + k;
                    dg += 2*balance + x[j];
                    balance += 2*x[j];
                    if (d[j] != 2.0) throw std::runtime_error("Incorrect repeated coupon gradient");
                }
                if (y[i] != balance || d[offset] != 1.0 || d[offset+1] != dg)
                    throw std::runtime_error("Incorrect repeated coupon projection");
                total += balance;
                continue;
            }
            const auto open = x[offset], growth = x[offset+1], payment = x[offset+2];
            const bool sums = kind == Case::sums;
            double value = open + n*(payment + (sums ? 1.0 : 0.0));
            double db = 1.0, dg = sums ? n : n*open + (n*(n-1)/2)*payment;
            double dp = kind == Case::coupons ? 1.0 : n;
            if (growth == -1.0) {
                // Every pair of steps returns to the opening balance.
                db = steps%2 ? -1.0 : 1.0;
                dp = steps%2 ? 1.0 : 0.0;
                value = db*open + dp*payment;
                dg = db * (static_cast<double>(steps/2)*payment - n*open);
            } else if (growth == 0.0) {
                value = payment;
                db = 0.0;
                dg = payment; // The preceding balance after at least two steps.
                dp = 1.0;
            }
            if (y[i] != value || d[offset] != db || d[offset+1] != dg)
                throw std::runtime_error("Incorrect projected balance or gradient");
            for (Size j = 2; j < stride; ++j)
                if (d[offset+j] != dp) throw std::runtime_error("Incorrect payment gradient");
            total += y[i];
        }
        return total;
    }
};
} // namespace

int main(int argc, char** argv) {
    const std::string_view flag = argc > 1 ? argv[1] : "";
    const auto kind = flag == "--sums" ? Case::sums :
                      flag == "--mixed" ? Case::mixed :
                      flag == "--coupons" ? Case::coupons :
                      flag == "--pairs" ? Case::pairs :
                      flag == "--ladder" ? Case::ladder : Case::projection;
    const int first = kind == Case::projection ? 1 : 2;
    const bool smoke = argc == first + 1 && std::string_view(argv[first]) == "--smoke";
    if (argc != first && !smoke) return 2;
    const Size steps = kind == Case::mixed ? 4097 :
                       kind == Case::ladder ? 2049 :
                       kind == Case::pairs ? (smoke ? 514 : 2048) :
                       smoke && kind != Case::sums ? 257 :
                       kind == Case::coupons ? 1024 : 4096;
    const Size rows = smoke ? 67 : kind == Case::ladder ? 515 :
                      kind == Case::coupons || kind == Case::pairs ? 1027 : 4096;
    const Size samples = smoke ? 1 : 7;
    const auto f = projection(steps, kind);
    const af::Accelerator plan(f, af::Backend::automatic, af::Compilation::jit);
    constexpr auto mode = af::WorkspaceMode::valuesAndGradients;
    af::ParallelEvaluator one(plan, 1, mode, 1), four(plan, 4, mode, 1);
    std::array<af::ParallelEvaluator*, 2> pools{&one, &four};
    std::array<Buffer, 2> times{Buffer(samples), Buffer(samples)};
    Scenarios batch(rows, steps, kind);
    double total = 0;
    for (Size cycle = 0; cycle <= samples; ++cycle) {
        for (Size j = 0; j < pools.size(); ++j) {
            const auto k = (cycle+j)%pools.size();
            auto start = Clock::now();
            pools[k]->evaluate(batch.x, rows, batch.y, &batch.d);
            auto elapsed = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
            if (cycle) times[k][cycle-1] = elapsed;
            total = batch.verify(kind);
        }
    }
    std::cout << (kind == Case::sums ? "Packed sums, " : kind == Case::mixed ? "Mixed projection, " :
                  kind == Case::ladder ? "Growth and coupon ladder, " :
                  kind == Case::pairs ? "Repeated coupons, " :
                  kind == Case::coupons ? "Separate coupons, " : "Packed reverse, ")
              << af::backendName(plan.backend())
              << (plan.compiled() ? " JIT" : " interpreted") << ", rows " << rows
              << ", nodes " << f.nodeCount() << ", samples " << samples << '\n'
              << "Shared map bytes " << plan.mappingBytes() << ", code bytes " << plan.codeBytes() << '\n'
              << "Workers Workspace_bytes Median_ms Total\n";
    for (Size k = 0; k < pools.size(); ++k) {
        auto& t = times[k];
        std::sort(t.begin(), t.end());
        std::cout << pools[k]->workers() << " " << pools[k]->workspaceBytes() << " "
                  << std::fixed << std::setprecision(6) << t[samples/2] << " " << total << '\n';
    }
}
