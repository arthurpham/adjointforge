#pragma once

#include "common.hpp"

namespace finance {
struct Curves {
    static constexpr Size years = 12, periods = 2*years, columns = years+periods, rows = 4097;
    static constexpr double valueTolerance = 2e-11, riskTolerance = 2e-7;

    double step(Size) const { return 1e-6; }

    void market(Size row, double* x) const {
        const double shift = row == 1 ? -0.024 : 0.009*std::sin(0.037*row);
        const double slope = 0.00055 + 0.00033*std::sin(0.017*row);
        for (Size i = 0; i < years; ++i)
            x[i] = 0.018 + shift + slope*(i+1);
        for (Size i = 0; i < periods; ++i)
            x[years+i] = 0.020 + shift + 0.5*slope*(i+1) + 0.0006*std::sin(0.31*i);
    }

    template<class T>
    struct Factors {
        std::array<T, periods+1> discount, projection;
        explicit Factors(const T* quotes) {
            using std::sqrt;
            discount[0] = projection[0] = 1.0;
            T annuity = 0;
            for (Size i = 1; i <= years; ++i) {
                const auto& rate = quotes[i-1];
                discount[2*i] = (1.0-rate*annuity)/(1.0+rate);
                annuity += discount[2*i];
                discount[2*i-1] = sqrt(discount[2*i-2]*discount[2*i]);
            }
            // Each successive par swap pins down one additional floating coupon.
            annuity = 0;
            T previous = 0;
            for (Size i = 1; i <= periods; ++i) {
                annuity += 0.5*discount[i];
                const T fixed = quotes[years+i-1]*annuity;
                projection[i] = projection[i-1]/(1.0+(fixed-previous)/discount[i]);
                previous = fixed;
            }
        }
    };

    template<class T>
    T operator()(const T* x) const {
        const Factors<T> f(x);
        T pv = 0, annuity = 0, floating = 0;
        // A ladder of payer swaps ending at year 12. Reuse the tail cash flows.
        for (Size end = periods; end > 0; --end) {
            annuity += 0.5*f.discount[end];
            floating += f.discount[end]*(f.projection[end-1]/f.projection[end]-1.0);
            pv += (1.0+0.03*end)*(floating-(0.021+0.00025*end)*annuity);
        }
        // Three compounded six-month resets, paid at each 18-month maturity.
        for (Size i = 3; i <= periods; i += 3)
            pv += 2.0*f.discount[i]*(f.projection[i-3]/f.projection[i]-1.0-1.5*0.024);
        return pv;
    }

    void check(const double* x) const {
        const Factors<double> f(x);
        double fixed = 0, floating = 0, annual = 0;
        for (Size i = 1; i <= periods; ++i) {
            if (!(f.discount[i] > 0 && f.projection[i] > 0))
                throw std::runtime_error("Invalid curve factor");
            if (i%2 == 0) {
                annual += f.discount[i];
                requireClose("OIS quote", (1.0-f.discount[i])/annual, x[i/2-1], 1e-14);
            }
            fixed += 0.5*f.discount[i];
            floating += f.discount[i]*(f.projection[i-1]/f.projection[i]-1.0);
            requireClose("Term quote", floating/fixed, x[years+i-1], 1e-14);
        }
    }
};
} // namespace finance
