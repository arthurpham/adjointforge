#pragma once

#include "common.hpp"
#include <adjointforge/reduction.hpp>

namespace finance {
namespace cva {
constexpr Size years = 5, dates = 4*years, outputs = dates+1, groups = 32;
constexpr double dt = 0.25;
enum Factor : Size { spot, vol, rate, dividend, recovery, hazard, columns = hazard+years };
constexpr std::array<double, years> units{1.2, -0.4, 0.9, -0.5, 1.3};
constexpr std::array<double, years> strikes{100, 102, 106, 109, 112};

// Address the pair and the step directly. Scheduling and the SIMD width
// cannot change the path assigned to an absolute row.
inline void normalPair(Size row, Size pair, double& even, double& odd) {
    constexpr double scale = 1.0/4294967296.0;
    const auto counter = (row/2)*(dates/2)+pair;
    std::uint64_t bits = (counter+1)*UINT64_C(0x9e3779b97f4a7c15);
    bits = (bits^(bits >> 30))*UINT64_C(0xbf58476d1ce4e5b9);
    bits = (bits^(bits >> 27))*UINT64_C(0x94d049bb133111eb);
    bits ^= bits >> 31;
    const double u = (static_cast<std::uint32_t>(bits)+0.5)*scale;
    const double v = (static_cast<std::uint32_t>(bits >> 32)+0.5)*scale;
    const double radius = (row%2 ? -1.0 : 1.0)*std::sqrt(-2.0*std::log(u));
    even = radius*std::cos(6.283185307179586*v);
    odd = radius*std::sin(6.283185307179586*v);
}

inline void draw(Size row, double* z) {
    for (Size k = 0; k < dates; k += 2) normalPair(row, k/2, z[k], z[k+1]);
}

template<class T>
std::array<T, outputs> path(const T* x, const T* z) {
    using std::exp;
    // Roll the live forwards back to each date, just before settlement.
    const T df = exp(-x[rate]*dt), carry = exp(-x[dividend]*dt);
    std::array<T, dates> shares{}, cash{};
    for (Size k = dates; k-- > 0;) {
        if (k+1 < dates) {
            shares[k] = carry*shares[k+1];
            cash[k] = df*cash[k+1];
        }
        if (k%4 == 3) {
            shares[k] += units[k/4];
            cash[k] += units[k/4]*strikes[k/4];
        }
    }
    const T drift = (x[rate]-x[dividend]-0.5*x[vol]*x[vol])*dt;
    const T diffusion = 0.5*x[vol];
    std::array<T, outputs> out{};
    T underlying = x[spot], survival = 1, discount = 1, conditional = 1;
    for (Size k = 0; k < dates; ++k) {
        if (k%4 == 0) conditional = exp(-dt*x[hazard+k/4]);
        underlying *= exp(drift+diffusion*z[k]);
        discount *= df;
        const T net = underlying*shares[k]-cash[k];
        out[k+1] = discount*af::select(net > 0.0, net, 0.0);
        const T next = survival*conditional;
        out[0] += (survival-next)*out[k+1];
        survival = next;
    }
    out[0] *= 1.0-x[recovery];
    return out;
}

inline double bumpSize(Size j) {
    if (j == spot) return 1e-6;
    if (j == rate || j == dividend) return 1e-8;
    return 1e-7;
}

// A two-sided price bump crossing a netting boundary estimates a different
// quantity from the pathwise derivative. Check the fixed path set outside
// the timer, including paths whose small exposures cancel in the total.
inline void checkBumpGrid(const Buffer& market, Size paths) {
    auto x = market;
    for (Size i = 0; i < paths; ++i) {
        double z[dates];
        draw(i, z);
        for (Size j = spot; j <= dividend; ++j) {
            x[j] = market[j]+bumpSize(j);
            const auto upper = path(x.data(), z);
            x[j] = market[j]-bumpSize(j);
            const auto lower = path(x.data(), z);
            x[j] = market[j];
            for (Size k = 1; k < outputs; ++k)
                if ((upper[k] > 0) != (lower[k] > 0))
                    throw std::runtime_error("CVA bump crosses zero exposure");
        }
    }
}

inline void simulate(Report& report, const Buffer& market, Buffer& partials) {
    std::fill(report.values.begin(), report.values.end(), 0.0);
    std::fill(report.risks.begin(), report.risks.end(), 0.0);
    std::fill(partials.begin(), partials.end(), 0.0);
    const Size count = report.rows/groups;
    std::array<double, columns> x{};
    std::copy(market.begin(), market.end(), x.begin());
    for (Size group = 0; group < groups; ++group) {
        std::array<double, columns> risk{};
        double* sums = partials.data()+group*outputs;
        for (Size i = 0; i < count; ++i) {
            double z[dates];
            draw(group*count+i, z);
            const auto result = path(x.data(), z);
            for (Size j = 0; j < outputs; ++j) sums[j] += result[j];
            if (report.config.derivatives()) {
                for (Size j = 0; j < columns; ++j) {
                    const double h = bumpSize(j);
                    x[j] = market[j]+h;
                    const double up = path(x.data(), z)[0];
                    x[j] = market[j]-h;
                    risk[j] += (up-path(x.data(), z)[0])/(2*h);
                    x[j] = market[j];
                }
            }
        }
        for (Size j = 0; j < outputs; ++j) report.values[j] += sums[j];
        for (Size j = 0; j < report.risks.size(); ++j) report.risks[j] += risk[j];
    }
}

// Use discounted terminal cash flows and cumulative Brownian motion instead
// of stepping the spot and forward values. Differentiate the active cash flows
// and each bucket's survival interval directly.
struct Reference {
    std::array<double, outputs> mean{}, exact{};
    std::array<double, columns> gradient{};

    Reference(const Buffer& x, Size paths) {
        Buffer w(paths, 0.0), odd(paths);
        std::array<double, years> previous{};
        double survival = 1;
        for (Size k = 0; k < dates; ++k) {
            const double t = (k+1)*dt;
            double stock = 0, fixed = 0, stockTime = 0, fixedTime = 0, integral = 0;
            std::array<double, years> duration{};
            for (Size j = 0; j < years; ++j) {
                duration[j] = std::clamp(t-double(j), 0.0, 1.0);
                integral += duration[j]*x[hazard+j];
                const double maturity = j+1.0;
                if (maturity < t) continue;
                const double a = units[j]*x[spot]*std::exp(-x[dividend]*maturity);
                const double b = units[j]*strikes[j]*std::exp(-x[rate]*maturity);
                stock += a;
                fixed += b;
                stockTime += maturity*a;
                fixedTime += maturity*b;
            }
            const double next = std::exp(-integral);
            const double probability = survival-next, loss = probability*(1-x[recovery]);
            const double width = x[vol]*std::sqrt(t);
            const double d = std::log(stock/fixed)/width+0.5*width;
            exact[k+1] = stock*af::normal_cdf(d)-fixed*af::normal_cdf(d-width);
            exact[0] += loss*exact[k+1];

            for (Size i = 0; i < paths; ++i) {
                double even = 0;
                if (k%2 == 0) normalPair(i, k/2, even, odd[i]);
                w[i] += 0.5*(k%2 == 0 ? even : odd[i]);
                const double move = std::exp(x[vol]*w[i]-0.5*width*width);
                const double exposure = stock*move-fixed;
                if (exposure <= 0) continue;
                mean[k+1] += exposure;
                gradient[spot] += loss*stock*move/x[spot];
                gradient[vol] += loss*stock*move*(w[i]-x[vol]*t);
                gradient[rate] += loss*fixedTime;
                gradient[dividend] -= loss*stockTime*move;
            }
            mean[k+1] /= paths;
            mean[0] += loss*mean[k+1];
            gradient[recovery] -= probability*mean[k+1];
            for (Size j = 0; j < years; ++j)
                gradient[hazard+j] += (1-x[recovery])*mean[k+1]*
                                      (duration[j]*next-previous[j]*survival);
            survival = next;
            previous = duration;
        }
        for (Size j = 0; j < recovery; ++j) gradient[j] /= paths;
    }
};

inline void run(Config config) {
    const auto start = Clock::now();
    const Size rows = config.smoke ? 1024 : 65536;
    const Buffer market{100, 0.21, 0.028, 0.012, 0.4, 0.011, 0.013, 0.015, 0.018, 0.022};
    Report report(config, rows, outputs, columns);
    Buffer partials(groups*outputs);
    const auto normalize = [&] {
        for (double& v : report.values) v /= rows;
        for (double& g : report.risks) g /= rows;
        for (double& p : partials) p /= rows/groups;
    };
    if (config.adjoint()) {
        af::Recorder recorder;
        const auto x = inputs(recorder, columns+dates);
        const auto y = path(x.data(), x.data()+columns);
        const auto plan = report.plan(recorder.finalizeAndReset(std::vector<af::Scalar>(y.begin(), y.end())));
        af::LoopReducer reducer(plan, columns, {groups, config.workers, 0});
        for (Size g = 0; g <= groups; ++g)
            if (reducer.firstRow(rows, g) != g*(rows/groups))
                throw std::runtime_error("Unbalanced Monte Carlo groups");
        report.workspace = reducer.workspaceBytes();
        report.measure(start, [&] {
            reducer.reduceGenerated(rows, {market.data(), columns},
                [](Size first, Size n, af::BufferView tile) {
                    for (Size i = 0; i < n; ++i) draw(first+i, tile.data+i*dates);
                }, {{report.values.data(), outputs}, {report.risks.data(), columns},
                    {partials.data(), partials.size()}});
            normalize();
        });
    } else {
        report.measure(start, [&] {
            simulate(report, market, partials);
            normalize();
        });
    }

    double z[dates];
    std::fill_n(z, dates, 0.5);
    if (!(path(market.data(), z)[0] > 0)) throw std::runtime_error("Missing positive exposure");
    auto control = market;
    control[recovery] = 1;
    requireClose("Full recovery", path(control.data(), z)[0], 0, 0);
    control = market;
    std::fill(control.begin()+hazard, control.end(), 0.0);
    requireClose("No defaults", path(control.data(), z)[0], 0, 0);
    if (config.method == "bumps") checkBumpGrid(market, rows);
    const Reference ref(market, rows);
    for (Size j = 0; j < outputs; ++j) {
        report.checkValue(j, ref.mean[j], 1e-10);
        double square = 0, sum = 0;
        for (Size g = 0; g < groups; ++g) {
            const double v = partials[g*outputs+j];
            sum += v;
            square += (v-ref.mean[j])*(v-ref.mean[j]);
        }
        requireClose("Grouped path mean", sum/groups, ref.mean[j], 1e-10);
        const double se = std::sqrt(square/(groups*(groups-1)));
        requireClose("Black expectation", ref.mean[j], ref.exact[j], 8*se);
    }
    for (Size j = 0; j < report.risks.size(); ++j)
        report.checkRisk(j, ref.gradient[j], config.method == "bumps" ? 1e-6 : 2e-10);
    report.emit(market, partials);
}
} // namespace cva
} // namespace finance
