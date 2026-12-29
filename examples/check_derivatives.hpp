#pragma once

#include <adjointforge/second_order.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

// Example test helper for smooth unary and binary rules. Bumped evaluations
// call the value callback only. Use separate step sizes in each input's units.
namespace derivative_check {
using Data = std::vector<double>;
enum class Result { agree, mismatch, unresolved };

struct Estimate {
    double supplied = 0, coarse = 0, fine = 0, noise = 0;

    Result assess(double absolute, double relative) const {
        if (!(absolute >= 0 && relative >= 0) || !std::isfinite(absolute) || !std::isfinite(relative))
            throw std::invalid_argument("Invalid derivative tolerances");
        const double tolerance = absolute + relative*std::abs(fine);
        if (!std::isfinite(tolerance) || !std::isfinite(coarse) || !std::isfinite(fine) ||
            !std::isfinite(noise) || noise > tolerance || std::abs(coarse-fine) > tolerance)
            return Result::unresolved;
        return std::abs(supplied-fine) <= tolerance ? Result::agree : Result::mismatch;
    }
};

struct Report {
    std::vector<Estimate> gradient, hessian; // row-major, empty Hessian for first order
};

// Compare the recorded derivatives at a single point with central
// differences at the chosen radii and at half those radii.
inline Report inspect(const adjointforge::Function& f, const Data& point, const Data& steps,
                      bool secondOrder = true) {
    const auto n = f.inputCount();
    if ((n != 1 && n != 2) || f.outputCount() != 1 || point.size() != n || steps.size() != n)
        throw std::invalid_argument("Expected a unary or binary rule with one output");
    for (std::size_t i = 0; i < n; ++i) {
        const double x = point[i], h = steps[i];
        if (!std::isfinite(x+h) || !std::isfinite(x-h) || !std::isfinite((x+h)-(x-h)) ||
            !(x-h < x-h/2 && x-h/2 < x && x < x+h/2 && x+h/2 < x+h))
            throw std::invalid_argument("Expected two distinct representable bumps on each side");
    }

    auto w = f.createWorkspace();
    auto arg = point;
    const auto value = [&]() {
        w.setInputs(arg);
        f.forward(w);
        return w.value();
    };
    const double center = value();
    f.reverse(w);
    Report result;
    result.gradient.resize(n);
    for (std::size_t i = 0; i < n; ++i) result.gradient[i].supplied = w.gradient(i);
    if (secondOrder) {
        const adjointforge::SecondOrder second(f);
        auto scratch = second.createWorkspace();
        Data matrix(n*n);
        second.hessian(scratch, point, matrix);
        result.hessian.resize(n*n);
        for (std::size_t i = 0; i < n*n; ++i) result.hessian[i].supplied = matrix[i];
    }

    // Heuristic roundoff floor for the subtraction of nearby values. A
    // noisy solver can require much larger bumps than this estimate implies.
    constexpr double eps = 8*std::numeric_limits<double>::epsilon();
    for (double scale : {1.0, 0.5}) {
        const auto save = [scale](Estimate& entry, double estimate, double noise) {
            if (scale == 1) entry.coarse = estimate;
            else entry.fine = estimate;
            if (!std::isfinite(noise) || noise > entry.noise) entry.noise = noise;
        };
        Data lo(n), hi(n);
        for (std::size_t i = 0; i < n; ++i) {
            lo[i] = point[i] - scale*steps[i];
            hi[i] = point[i] + scale*steps[i];
            arg[i] = hi[i];
            const double plus = value();
            arg[i] = lo[i];
            const double minus = value();
            arg[i] = point[i];
            const double span = hi[i] - lo[i];
            const double error = eps*(std::max)({std::abs(plus), std::abs(minus), std::abs(center)});
            save(result.gradient[i], (plus-minus)/span, error/span);
            if (secondOrder) {
                const double up = (plus-center)/(hi[i]-point[i]);
                const double down = (center-minus)/(point[i]-lo[i]);
                save(result.hessian[i*n+i], (up-down)/(0.5*span), 4*error/span/span);
            }
        }
        if (secondOrder && n == 2) {
            const auto corner = [&](double x, double y) {
                arg[0] = x;
                arg[1] = y;
                return value();
            };
            const double pp = corner(hi[0], hi[1]), pm = corner(hi[0], lo[1]);
            const double mp = corner(lo[0], hi[1]), mm = corner(lo[0], lo[1]);
            arg = point;
            const double dx = hi[0]-lo[0], dy = hi[1]-lo[1];
            const double mixed = ((pp-pm)-(mp-mm))/dx/dy;
            const double noise = eps*(std::max)({std::abs(pp), std::abs(pm),
                                                 std::abs(mp), std::abs(mm)})/dx/dy;
            save(result.hessian[1], mixed, noise);
            save(result.hessian[2], mixed, noise);
        }
    }
    return result;
}
} // namespace derivative_check
