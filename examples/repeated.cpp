#include "repeated.hpp"
#include <adjointforge/custom.hpp>
#include <algorithm>
#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {
namespace af = adjointforge;
using Data = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr std::size_t chunk = 64, rows = 8;
constexpr double discount = 1.0 - 1.0/1048576;
constexpr double target = 0.125;

// Record a reusable transition or the final partial block with a custom loss.
af::Function record(std::size_t steps, std::size_t total = 0) {
    af::Recorder r;
    const auto payment = r.input();
    auto balance = r.input();
    const auto factor = r.constant(discount);
    for (std::size_t i = 0; i < steps; ++i) balance = balance*factor + payment;
    if (total) {
        const double scale = 1.0/static_cast<double>(total + 1);
        const af::CustomUnary loss(
            [scale](double pv) { const double d = scale*pv-target; return 0.5*d*d; },
            [scale](double pv) { return scale*(scale*pv-target); },
            [scale](double) { return scale*scale; });
        balance = loss(balance);
    }
    return r.finalizeAndReset(balance);
}

void check(double value, double expected) {
    if (!(std::abs(value-expected) <= 1e-9*(1.0+std::abs(expected))))
        throw std::runtime_error("Projection differs from the geometric series");
}

void run(std::size_t steps, af::Compilation mode, bool benchmark) {
    const auto transition = record(chunk);
    const auto finish = record(steps%chunk, steps);
    const auto begin = Clock::now();
    const af::HvpAccelerator block(transition, af::Backend::automatic, mode);
    const af::HvpAccelerator tail(finish, af::Backend::automatic, mode);
    const auto setup = std::chrono::duration<double, std::micro>(Clock::now()-begin).count();
    auto work = block.createWorkspace();
    auto last = tail.createWorkspace();
    repeated::Batch state(rows, 1);
    Data x(rows), v(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        x[i] = 0.875 + static_cast<double>(i)/8;
        v[i] = static_cast<double>(i)/4 - 0.75;
    }

    const double n = static_cast<double>(steps + 1);
    const double slope = -std::expm1(n*std::log(discount))/(n*(1.0-discount));
    const auto replay = [&] {
        state.reset(x, v);
        const auto start = Clock::now();
        for (std::size_t k = 0; k < steps/chunk; ++k) state.advance(block, work);
        state.advance(tail, last);
        const auto seconds = std::chrono::duration<double>(Clock::now()-start).count();
        for (std::size_t i = 0; i < rows; ++i) {
            const double residual = slope*x[i]-target;
            check(state.values()[i], 0.5*residual*residual);
            check(state.gradients()[i], slope*residual);
            check(state.products()[i], slope*slope*v[i]);
        }
        return seconds;
    };
    if (benchmark) replay(); // warm up
    Data times(benchmark ? 7 : 1);
    for (auto& sample : times) sample = replay();
    std::sort(times.begin(), times.end());
    std::cout << "Repeated projection, requested "
              << (mode == af::Compilation::jit ? "JIT" : "interpreted")
              << ", steps " << steps << ", rows " << rows << ", block " << chunk
              << ", backend " << af::backendName(block.backend())
              << ", block HVP JIT " << (block.compiledHvp() ? "yes" : "no")
              << "\nRecorded nodes " << transition.nodeCount()+finish.nodeCount()
              << ", code bytes " << block.codeBytes()+tail.codeBytes()
              << ", workspace bytes " << block.workspaceBytes()+tail.workspaceBytes()
              << ", batch bytes " << state.bufferBytes()
              << "\nPlan setup us " << setup << ", samples " << times.size()
              << ", median replay seconds " << std::setprecision(9) << times[times.size()/2]
              << "\nPayment Direction Loss Gradient HVP\n" << std::setprecision(17);
    for (std::size_t i = 0; i < rows; ++i)
        std::cout << x[i] << ' ' << v[i] << ' ' << state.values()[i] << ' '
                  << state.gradients()[i] << ' ' << state.products()[i] << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    std::size_t steps = 0;
    bool benchmark = false;
    auto mode = af::Compilation::jit;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!steps && arg == "--large") steps = 5000000;
        else if (!steps && arg == "--smoke") steps = 4099;
        else if (!benchmark && arg == "--benchmark") benchmark = true;
        else if (mode == af::Compilation::jit && arg == "--interpret") mode = af::Compilation::interpret;
        else {
            std::cerr << "Usage: adjointforge_repeated [--smoke | --large] [--interpret] [--benchmark]\n";
            return 2;
        }
    }
    run(steps ? steps : 262144, mode, benchmark);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
