#pragma once

#include "adjointforge.hpp"
#include "detail/curvature.hpp"

namespace adjointforge {

// Scratch for one evaluation stream. The workspace owns all four sweeps.
class SecondOrderWorkspace {
    friend class SecondOrder;
    Workspace first_;
    std::vector<double> tangent_, curvature_;

    explicit SecondOrderWorkspace(const Function& f)
        : first_(f.createWorkspace()), tangent_(f.nodeCount()), curvature_(f.nodeCount()) {}

public:
    SecondOrderWorkspace(const SecondOrderWorkspace&) = default;
    SecondOrderWorkspace(SecondOrderWorkspace&&) noexcept = default;
    SecondOrderWorkspace& operator=(SecondOrderWorkspace other) noexcept {
        std::swap(first_, other.first_);
        tangent_.swap(other.tangent_);
        curvature_.swap(other.curvature_);
        return *this;
    }
};

// Forward differentiation of a reverse sweep for one selected output.
class SecondOrder {
    friend class HvpAccelerator;
    using Scratch = SecondOrderWorkspace;
    using Vector = std::vector<double>;
    using Index = detail::Index;
    Function f_;

    void check(const Scratch& w, const Vector& inputs, Index output) const {
        if (!f_.accepts(w.first_)) throw std::invalid_argument("Incompatible second-order workspace");
        if (output >= f_.outputCount()) throw std::out_of_range("Output index");
        if (inputs.size() != f_.inputCount()) throw std::invalid_argument("Wrong input size");
        for (double x : inputs) detail::inputValue(x);
    }

    void checkHessian(const Scratch& w, const Vector& inputs,
                      const Vector& matrix, Index output) const {
        check(w, inputs, output);
        const auto n = f_.inputCount();
        if (n && n > matrix.max_size() / n)
            throw std::length_error("Hessian exceeds vector capacity");
        if (&inputs == &matrix || matrix.size() != n * n)
            throw std::invalid_argument("Invalid Hessian destination");
    }

    void prepare(Scratch& w, const double* inputs, Index output) const {
        w.first_.setInputs(inputs, f_.inputCount());
        f_.forward(w.first_);
        f_.reverse(w.first_, output);
    }

    // A null direction selects a basis vector without allocating a temporary.
    void sweep(Scratch& w, Index output, const double* direction, Index column = 0) const {
        const auto& p = *f_.program_;
        const auto& v = w.first_.values_;
        const auto& bar = w.first_.adjoints_;
        auto& d = w.tangent_;
        auto& db = w.curvature_;
        detail::markPaths(p, v, d, &p.outputs[output]);
        if (direction) {
            std::copy_n(direction, p.inputs, d.begin());
        } else if (p.inputs) {
            std::fill_n(d.begin(), p.inputs, 0.0);
            d[column] = 1.0;
        }
        for (Index i = p.inputs; i < p.nodes.size(); ++i)
            d[i] = detail::checked(detail::tangent(p, i, v, d));

        std::fill(db.begin(), db.end(), 0.0);
        const auto add = [&](Index slot, double delta) {
            if (p.nodes[slot].active) db[slot] = detail::checked(db[slot] + delta);
        };
        for (Index i = p.nodes.size(); i-- > p.inputs;) {
            if (!p.nodes[i].active) continue;
            // Differentiate both factors of bar[i] * local_partial.
            if (db[i] != 0.0) detail::pullback(p.nodes, i, v, db[i], add);
            if (bar[i] != 0.0) detail::addCurvature(p.nodes, i, v, d, bar[i], add);
        }
    }

    double evaluateRow(Scratch& w, const double* inputs, const double* direction,
                       double* gradient, double* product, Index output) const {
        const auto n = f_.inputCount();
        for (Index j = 0; j < n; ++j) detail::inputValue(direction[j]);
        prepare(w, inputs, output);
        sweep(w, output, direction);
        if (n) {
            std::copy_n(w.first_.adjoints_.begin(), n, gradient);
            std::copy_n(w.curvature_.begin(), n, product);
        }
        return w.first_.value(output);
    }

    static void invalidate(Vector& v) {
        std::fill(v.begin(), v.end(), std::numeric_limits<double>::quiet_NaN());
    }

public:
    explicit SecondOrder(const Function& f) : f_(f) {}
    SecondOrderWorkspace createWorkspace() const { return Scratch(f_); }
    std::uint64_t workspaceBytes() const noexcept { return 2 * f_.workspaceBytes(); }

    // Return the value and write the gradient and Hessian-vector product.
    double evaluate(Scratch& w, const Vector& inputs, const Vector& direction,
                    Vector& gradient, Vector& product, Index output = 0) const {
        check(w, inputs, output);
        const auto n = f_.inputCount();
        if (direction.size() != n || gradient.size() != n || product.size() != n ||
            &gradient == &product || &inputs == &gradient || &inputs == &product ||
            &direction == &gradient || &direction == &product)
            throw std::invalid_argument("Invalid second-order buffers");
        for (double x : direction) detail::inputValue(x);
        try {
            return evaluateRow(w, inputs.data(), direction.data(), gradient.data(), product.data(), output);
        } catch (...) {
            invalidate(gradient);
            invalidate(product);
            throw;
        }
    }

    // Row-major dense Hessian. Reuse values and adjoints across columns.
    void hessian(Scratch& w, const Vector& inputs, Vector& matrix, Index output = 0) const {
        checkHessian(w, inputs, matrix, output);
        const auto n = f_.inputCount();
        try {
            prepare(w, inputs.data(), output);
            for (Index col = 0; col < n; ++col) {
                sweep(w, output, nullptr, col);
                for (Index row = 0; row < n; ++row)
                    matrix[row * n + col] = w.curvature_[row];
            }
        } catch (...) {
            invalidate(matrix);
            throw;
        }
    }
};

} // namespace adjointforge
