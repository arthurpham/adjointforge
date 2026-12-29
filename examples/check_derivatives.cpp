#include "check_derivatives.hpp"
#include "custom_option.hpp"
#include <exception>
#include <iomanip>
#include <iostream>

namespace {
bool compare(const char* label, const derivative_check::Estimate& e,
             double absolute, double relative) {
    using derivative_check::Result;
    const auto status = e.assess(absolute, relative);
    const auto message = status == Result::agree ? "agree" :
                         status == Result::mismatch ? "mismatch" : "unresolved";
    std::cout << label << ' ' << e.supplied << ' ' << e.coarse << ' ' << e.fine
              << ' ' << message << '\n';
    return status == Result::agree;
}
} // namespace

int main() try {
    adjointforge::Recorder r;
    const auto forward = r.input(), deviation = r.input();
    const auto call = custom_option::call(100.0);
    const auto f = r.finalize(call(forward, deviation));
    bool ok = true;
    std::cout << std::setprecision(10);
    for (double level : {85.0, 100.0, 120.0}) {
        // Absolute bumps are in price units and total standard deviation.
        const auto report = derivative_check::inspect(f, {level, 0.25}, {0.01, 0.0001});
        std::cout << "Forward " << level << "\nPartial Supplied Step HalfStep Result\n";
        ok &= compare("dx",  report.gradient[0], 1e-7, 1e-6);
        ok &= compare("dy",  report.gradient[1], 1e-6, 1e-6);
        ok &= compare("dxx", report.hessian[0], 1e-7, 1e-5);
        ok &= compare("dxy", report.hessian[1], 1e-7, 1e-5);
        ok &= compare("dyx", report.hessian[2], 1e-7, 1e-5);
        ok &= compare("dyy", report.hessian[3], 1e-4, 1e-5);
    }
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
