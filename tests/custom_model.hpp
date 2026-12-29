#pragma once

#include <adjointforge/custom.hpp>
#include <stdexcept>
#include <vector>

namespace custom_test {
namespace af = adjointforge;
using Data = std::vector<double>;
using Index = std::size_t;
using Binary = af::CustomBinary;

inline void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected a custom function error");
}

inline af::CustomUnary curve(double bias = 1.0) {
    return {[bias](double x) { return x*(0.5*x + bias); },
            [bias](double x) { return x+bias; },
            [](double) { return 1.0; }};
}

inline Binary quadratic() {
    return {[](double x, double y) { return x*x + 3*x*y + 4*y*y; },
            [](double x, double y) { return Binary::Gradient{2*x+3*y, 3*x+8*y}; },
            [](double, double) { return Binary::Hessian{2, 3, 8}; }};
}

inline af::Function model() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto b = quadratic();
    const auto z = b(x,y);
    return r.finalize({curve()(z)+x*y, z, b(x,2.0), b(2.0,y), b(x,x)});
}

struct Reference {
    Data values, gradient, tangents, product, matrix;
    Reference(double x, double y, double dx, double dy) {
        const double z = x*x+3*x*y+4*y*y, a = 2*x+3*y, b = 3*x+8*y;
        values = {0.5*z*z + z + x*y, z, x*x + 6*x + 16, 4 + 6*y + 4*y*y, 8*x*x};
        gradient = {(1+z)*a + y, (1+z)*b + x};
        tangents = {gradient[0]*dx + gradient[1]*dy, a*dx+b*dy,
                    (2*x+6)*dx, (6+8*y)*dy, 16*x*dx};
        const double xx = a*a + 2*(1+z), xy = a*b + 3*(1+z) + 1, yy = b*b + 8*(1+z);
        product = {xx*dx + xy*dy, xy*dx + yy*dy};
        matrix = {xx, xy, xy, yy};
    }
};
} // namespace custom_test
