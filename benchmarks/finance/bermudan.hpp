#pragma once

#include "common.hpp"
#include <type_traits>

namespace finance {
struct Bermudan {
    static constexpr Size steps = 20, columns = steps+2, rows = 513;
    static constexpr double dt = 0.5, strike = 0.026;
    static constexpr double valueTolerance = 2e-12, riskTolerance = 2e-7;
    enum class Exercise { last, annual, semiannual };

    double step(Size) const { return 1e-8; }

    void market(Size row, double* x) const {
        const double shift = row == 1 ? -0.022 : 0.006*std::sin(0.13*row);
        for (Size i = 0; i < steps; ++i)
            x[i] = 0.019 + shift + 0.00042*(i+1) + 0.0005*std::sin(0.4*i+0.07*row);
        x[steps] = 0.04 + 0.004*std::sin(0.17*row);
        x[steps+1] = 0.0105 + 0.002*std::sin(0.24*row);
    }

    template<class T>
    T operator()(const T* x, Exercise exercise = Exercise::annual, bool validate = false) const {
        using std::exp;
        using std::sqrt;
        const T a = x[steps], sigma = x[steps+1];
        const T rho = exp(-a*dt), dx = sigma*sqrt(3.0*(1.0-rho*rho)/(2.0*a));
        using Layer = std::array<T, 2*steps+1>;
        Layer down{}, mid{}, up{}, factor{};
        // The OU mean at each interior state stays within half a grid cell.
        // Match the exact one-step variance with a recombining trinomial tree.
        for (Size k = 1; k < 2*steps; ++k) {
            const double j = static_cast<double>(k)-steps;
            const T e = j*(rho-1.0);
            down[k] = 1.0/6.0+0.5*(e*e-e);
            mid[k] = 2.0/3.0-e*e;
            up[k] = 1.0/6.0+0.5*(e*e+e);
            factor[k] = exp((-dt*j)*dx);
            if constexpr (std::is_same_v<T, double>) {
                if (validate && (std::abs(e) >= 0.5 || down[k] < 0 || mid[k] < 0 || up[k] < 0))
                    throw std::runtime_error("Invalid tree transition");
            }
        }
        // Calibrate each level to the input discount bond via state prices.
        std::array<Layer, steps> discount{};
        Layer state{};
        state[steps] = 1.0;
        for (Size i = 0; i < steps; ++i) {
            const T bond = exp((-(i+1.0)*dt)*x[i]);
            T sum = 0;
            for (Size k = steps-i; k <= steps+i; ++k) sum += state[k]*factor[k];
            const T shift = bond/sum;
            Layer next{};
            for (Size k = steps-i; k <= steps+i; ++k) {
                discount[i][k] = shift*factor[k];
                const T price = state[k]*discount[i][k];
                next[k-1] += price*down[k];
                next[k] += price*mid[k];
                next[k+1] += price*up[k];
            }
            state = next;
            if constexpr (std::is_same_v<T, double>) {
                if (validate) {
                    double total = 0;
                    for (double v : state) total += v;
                    requireClose("Tree discount factor", total, bond, 2e-14);
                }
            }
        }
        // Ex-coupon payer swap value at a reset is par minus the fixed bond.
        Layer fixed{}, option{};
        fixed.fill(1.0);
        for (Size t = steps; t > 0; --t) {
            const Size i = t-1;
            const bool canExercise = i >= 2 && (exercise == Exercise::semiannual ||
                (exercise == Exercise::annual && i%2 == 0) || i == steps-2);
            Layer bond{}, value{};
            for (Size k = steps-i; k <= steps+i; ++k) {
                const auto expect = [&](const Layer& v) {
                    return down[k]*v[k-1] + mid[k]*v[k] + up[k]*v[k+1];
                };
                bond[k] = discount[i][k]*(expect(fixed)+strike*dt);
                const T hold = discount[i][k]*expect(option);
                const T swap = 1.0-bond[k];
                value[k] = canExercise ? af::select(swap > hold, swap, hold) : hold;
            }
            fixed = bond;
            option = value;
        }
        return option[steps];
    }

    void check(const double* x) const {
        const double european = (*this)(x, Exercise::last);
        const double bermudan = (*this)(x, Exercise::annual, true);
        const double all = (*this)(x, Exercise::semiannual);
        if (!(0 <= european && european <= bermudan && bermudan <= all))
            throw std::runtime_error("Inconsistent exercise rights");
    }
};
} // namespace finance
