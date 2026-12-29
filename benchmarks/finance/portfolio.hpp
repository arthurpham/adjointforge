#pragma once

#include "common.hpp"

namespace finance {
struct Portfolio {
    static constexpr Size years = 10, columns = years+6, rows = 129;
    static constexpr double valueTolerance = 2e-9, riskTolerance = 6e-6;
    enum Factor : Size { foreignRate = years, fx, stock, dividend, equityVol, normalVol };
    enum Product : Size { bond, swap, caplet, currency, equity, products };

    struct Trade {
        Product type;
        Size year;
        double weight, strike;
        bool call;
    };
    std::vector<Trade> book;

    explicit Portfolio(bool smoke) {
        const Size count = smoke ? 87 : 4096;
        book.reserve(count);
        for (Size i = 0; i < count; ++i) {
            const Size serial = i/products;
            const auto type = static_cast<Product>(i%products);
            const Size first = type == caplet ? 2 : 1;
            const Size t = first+(7*serial+3*type)%(years+1-first);
            const double n = (i%7 < 3 ? -1.0 : 1.0)*(0.5+0.01*((53*i)%101));
            const double u = static_cast<double>((71*i)%257)/256.0;
            const double k = type == equity ? 75+50*u : type == currency ? 0.9+0.4*u : 0.01+0.03*u;
            book.push_back({type, t, n, k, serial%3 != 0});
        }
    }

    double step(Size j) const { return j == stock ? 1e-3 : 1e-6; }

    void market(Size row, double* x) const {
        const double shift = row == 1 ? -0.024 : 0.009*std::sin(0.13*row);
        for (Size i = 0; i < years; ++i)
            x[i] = 0.018 + shift + 0.00072*(i+1) + 0.0005*std::sin(0.32*i+0.12*row);
        x[foreignRate] = 0.011 + 0.6*shift;
        x[fx] = 1.08 + 0.12*std::sin(0.07*row);
        x[stock] = 100 + 17*std::sin(0.21*row);
        x[dividend] = 0.014 + 0.003*std::sin(0.19*row);
        x[equityVol] = 0.21 + 0.05*std::sin(0.37*row);
        x[normalVol] = 0.008 + 0.0015*std::sin(0.17*row);
    }

    template<class T>
    T operator()(const T* x) const {
        using std::exp;
        using std::log;
        std::array<T, years+1> df{}, annuity{}, foreign{}, prepaid{}, forward{};
        df[0] = 1.0;
        for (Size t = 1; t <= years; ++t) {
            const auto time = static_cast<double>(t);
            df[t] = exp(-time*x[t-1]);
            annuity[t] = annuity[t-1]+df[t];
            foreign[t] = x[fx]*exp(-time*x[foreignRate]);
            prepaid[t] = x[stock]*exp(-time*x[dividend]);
            forward[t] = df[t-1]/df[t]-1.0;
        }
        T net = 0;
        for (const auto& trade : book) {
            const Size t = trade.year;
            const double k = trade.strike;
            T pv;
            switch (trade.type) {
            case bond: pv = df[t]+k*annuity[t]; break;
            case swap: pv = 1.0-df[t]-k*annuity[t]; break;
            case caplet: {
                const T width = x[normalVol]*std::sqrt(t-1.0);
                const T diff = forward[t]-k, d = diff/width;
                pv = df[t]*(diff*af::normal_cdf(d)+width*af::normal_pdf(d));
                break;
            }
            case currency: pv = foreign[t]-k*df[t]; break;
            case equity: {
                const double sign = trade.call ? 1.0 : -1.0;
                const T width = x[equityVol]*std::sqrt(static_cast<double>(t));
                const T strike = k*df[t];
                const T d1 = log(prepaid[t]/strike)/width + 0.5*width;
                pv = 0.01*sign*(prepaid[t]*af::normal_cdf(sign*d1)
                                -strike*af::normal_cdf(sign*(d1-width)));
                break;
            }
            default: throw std::logic_error("Unknown product");
            }
            net += trade.weight*pv;
        }
        return net;
    }

    void check(const double* x) const {
        // Only FX forwards load on the exchange rate. A unit move is exact.
        std::array<double, columns> shifted{};
        std::copy_n(x, columns, shifted.begin());
        shifted[fx] += 1.0;
        double fxDelta = 0;
        for (const auto& trade : book)
            if (trade.type == currency)
                fxDelta += trade.weight*std::exp(-x[foreignRate]*trade.year);
        requireClose("FX forward delta", (*this)(shifted.data())-(*this)(x), fxDelta, 1e-10);
    }
};
} // namespace finance
