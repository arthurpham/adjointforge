#pragma once

#include <adjointforge/hvp.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Example for scalar-state recurrences. Each block maps (x, s) to F(x, s).
// The parameters x stay fixed. Only the state s changes between calls.
namespace repeated {

class Batch {
    using Data = std::vector<double>;
    using Index = std::size_t;
    const Index rows_, parameters_;
    Data point_, direction_, partial_, localProduct_; // rows by (parameters + 1)
    Data state_, gradient_, product_;                // global sensitivities
    bool ready_ = false;

    static Index cells(Index rows, Index parameters) {
        if (!rows || !parameters) throw std::invalid_argument("Expected nonempty scenarios");
        if (parameters >= Data().max_size()/rows)
            throw std::length_error("Scenario array exceeds vector capacity");
        return rows*(parameters+1);
    }

    static double checked(double x) {
        if (!std::isfinite(x)) throw std::overflow_error("Nonfinite recurrence result");
        return x;
    }

    void requireReady() const {
        if (!ready_) throw std::logic_error("Reset the recurrence before use");
    }

public:
    Batch(Index rows, Index parameters)
        : rows_(rows), parameters_(parameters), point_(cells(rows, parameters)),
          direction_(point_.size()), partial_(point_.size()), localProduct_(point_.size()),
          state_(rows), gradient_(rows*parameters), product_(rows*parameters) {}
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;

    std::uint64_t bufferBytes() const noexcept {
        return sizeof(double)*(4ull*point_.size() + state_.size() + 2ull*gradient_.size());
    }

    // Initial balance s = x[0]. The initial gradient is the first basis vector.
    void reset(const Data& points, const Data& directions) {
        if (points.size() != gradient_.size() || directions.size() != gradient_.size())
            throw std::invalid_argument("Invalid recurrence inputs");
        ready_ = false;
        for (Index i = 0; i < rows_; ++i) {
            const Index base = i*(parameters_+1);
            for (Index j = 0; j < parameters_; ++j) {
                const Index k = i*parameters_+j;
                if (!std::isfinite(points[k]) || !std::isfinite(directions[k]))
                    throw std::domain_error("Expected finite recurrence inputs");
                point_[base+j] = points[k];
                direction_[base+j] = directions[k];
            }
        }
        for (Index i = 0; i < rows_; ++i) {
            const Index base = i*(parameters_+1), last = base+parameters_;
            state_[i] = point_[last] = point_[base];
            direction_[last] = direction_[base];
            for (Index j = 0; j < parameters_; ++j) {
                gradient_[i*parameters_+j] = j == 0 ? 1.0 : 0.0;
                product_[i*parameters_+j] = 0.0;
            }
        }
        ready_ = true;
    }

    // Use output zero for the next state. Discard partial updates on failure.
    void advance(const adjointforge::HvpAccelerator& block, adjointforge::HvpWorkspace& work) {
        requireReady();
        ready_ = false;
        block.evaluate(work, point_, direction_, rows_, state_, partial_, localProduct_);
        for (Index i = 0; i < rows_; ++i) {
            const Index base = i*(parameters_+1), last = base+parameters_;
            const double fs = partial_[last], qs = localProduct_[last];
            double tangent = 0.0;
            for (Index j = 0; j < parameters_; ++j) {
                const Index k = i*parameters_+j;
                // q = Hessian(F) * (v, dot(s)). The previous gradient is
                // still needed for the mixed term in the product update.
                product_[k] = checked(localProduct_[base+j] + qs*gradient_[k] + fs*product_[k]);
                gradient_[k] = checked(partial_[base+j] + fs*gradient_[k]);
                tangent += direction_[base+j]*gradient_[k];
            }
            point_[last] = state_[i];
            direction_[last] = checked(tangent);
        }
        ready_ = true;
    }

    const Data& values() const { requireReady(); return state_; }
    const Data& gradients() const { requireReady(); return gradient_; }
    const Data& products() const { requireReady(); return product_; }
};

} // namespace repeated
