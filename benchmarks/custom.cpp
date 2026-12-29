#include "../examples/custom_option.hpp"
#include <adjointforge/second_order.hpp>
#include <adjointforge/registry.hpp>
#ifdef AF_BENCH_ACCELERATION
#include <adjointforge/hvp.hpp>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace af = adjointforge;
using Data = std::vector<double>;
using Index = std::size_t;
using Clock = std::chrono::steady_clock;

double strike(Index i) { return 70.0 + 2.0*static_cast<double>(i); }

// The ID is the strike in cents in this model's schema.
std::uint64_t id(Index i) { return 7000 + 200*i; }

af::Function portfolio(Index size, bool custom, af::CustomRegistry& writer) {
    af::Recorder r;
    const auto forward = r.input(), deviation = r.input();
    af::Scalar sum = 0;
    for (Index i = 0; i < size; ++i) {
        const double k = strike(i);
        if (custom) {
            const auto call = custom_option::call(k);
            writer.bind(id(i), call);
            sum += call(forward, deviation);
        } else {
            const auto a = af::log(forward/k)/deviation + 0.5*deviation;
            sum += forward*af::normal_cdf(a) - k*af::normal_cdf(a-deviation);
        }
    }
    return r.finalize(sum);
}

struct Result {
    double value = 0, delta = 0, vega = 0;
};

// Independent value and gradient. The alternative vega formula uses
// the strike and the density at d2. Differentiate it numerically below.
Result reference(Index count, double f, double s) {
    const auto cdf = [](double x) { return 0.5*std::erfc(-x/std::sqrt(2.0)); };
    Result out;
    for (Index i = 0; i < count; ++i) {
        const double k = strike(i);
        const double b = (std::log(f)-std::log(k))/s - 0.5*s;
        out.value += f*cdf(b+s) - k*cdf(b);
        out.delta += cdf(b+s);
        out.vega += k*std::exp(-0.5*b*b)/std::sqrt(2.0*std::acos(-1.0));
    }
    return out;
}

struct Outputs {
    Data values, gradients, products;
    explicit Outputs(Index rows) : values(rows), gradients(rows*2), products(rows*2) {}
    double checksum() const {
        double sum = 0;
        for (const auto* data : {&values, &gradients, &products})
            for (double v : *data) sum += v;
        return sum;
    }
    void validate(const Outputs& expected) const {
        auto compare = [](const Data& x, const Data& y, double tolerance) {
            for (Index i = 0; i < x.size(); ++i)
                if (!(std::abs(x[i]-y[i]) <= tolerance*(1+std::abs(y[i]))))
                    throw std::runtime_error("Custom option mismatch at entry " + std::to_string(i));
        };
        compare(values, expected.values, 1e-11);
        compare(gradients, expected.gradients, 1e-10);
        compare(products, expected.products, 2e-8);
    }
};

struct Scenarios {
    Index rows;
    Data inputs, directions;
    Outputs expected;
    Scenarios(Index count, Index n) : rows(n), inputs(2*n), directions(2*n), expected(n) {
        for (Index i = 0; i < rows; ++i) {
            const double f = inputs[2*i] = 75.0 + 0.2*static_cast<double>(i);
            const double s = inputs[2*i+1] = 0.16 + 0.01*static_cast<double>(i%27);
            const double df = directions[2*i] = 1;
            const double ds = directions[2*i+1] = i%2 ? 0.015 : -0.02;
            constexpr double h = 0.01;
            const auto shifted = [&](double t) { return reference(count, f+t*df, s+t*ds); };
            const auto base = shifted(0), plus = shifted(h), minus = shifted(-h);
            const auto high = shifted(2*h), low = shifted(-2*h);
            expected.values[i] = base.value;
            expected.gradients[2*i] = base.delta;
            expected.gradients[2*i+1] = base.vega;
            expected.products[2*i] = (8*(plus.delta-minus.delta) - (high.delta-low.delta))/(12*h);
            expected.products[2*i+1] = (8*(plus.vega-minus.vega) - (high.vega-low.vega))/(12*h);
        }
    }
};

template<class Run>
void measure(const std::string& name, const Scenarios& s, Index samples, Run run) {
    Outputs out(s.rows);
    run(out);
    out.validate(s.expected);
    Data times(samples);
    double checksum = 0;
    for (auto& time : times) {
        const auto start = Clock::now();
        run(out);
        const auto end = Clock::now();
        time = std::chrono::duration<double, std::micro>(end-start).count()/static_cast<double>(s.rows);
        checksum += out.checksum();
    }
    out.validate(s.expected);
    std::sort(times.begin(), times.end());
    std::cout << name << ' ' << std::fixed << std::setprecision(3) << times[samples/2]
              << " us/scenario, checksum " << std::setprecision(7) << checksum << '\n';
}

struct Archive {
    Index bytes = 0;
    double save = 0, load = 0;
};

af::Function roundTrip(Index count, bool custom, Index samples, Archive& result) {
    af::CustomRegistry writer, reader;
    const auto f = portfolio(count, custom, writer);
    if (custom)
        for (Index i = count; i-- > 0;) reader.bind(id(i), custom_option::call(strike(i)));
    const auto bytes = writer.serialize(f);
    const auto restored = reader.deserialize(bytes);
    if (reader.serialize(restored) != bytes || restored.customFunctionCount() != writer.size())
        throw std::runtime_error("Invalid restored model");
    Data saves(samples), loads(samples);
    for (Index i = 0; i < samples; ++i) {
        const auto start = Clock::now();
        const auto encoded = writer.serialize(f);
        const auto between = Clock::now();
        const auto loaded = reader.deserialize(encoded);
        const auto stop = Clock::now();
        saves[i] = std::chrono::duration<double, std::micro>(between-start).count();
        loads[i] = std::chrono::duration<double, std::micro>(stop-between).count();
        if (encoded != bytes || loaded.nodeCount() != f.nodeCount())
            throw std::runtime_error("Inconsistent custom archive");
    }
    std::sort(saves.begin(), saves.end());
    std::sort(loads.begin(), loads.end());
    result = {bytes.size(), saves[samples/2], loads[samples/2]};
    return restored;
}

void benchmark(bool smoke) {
    const Index count = smoke ? 5 : 32, samples = smoke ? 1 : 7;
    const Scenarios s(count, smoke ? 17 : 257);
    std::cout << "Call strip, strikes " << count << ", rows " << s.rows << ", samples " << samples << '\n';
    Archive results[2];
    for (bool custom : {false,true}) {
        const auto f = roundTrip(count, custom, samples, results[custom]);
        const std::string name = custom ? "Custom" : "Expanded";
        const af::SecondOrder model(f);
        auto w = model.createWorkspace();
        std::cout << name << " nodes " << f.nodeCount() << ", rules " << f.customFunctionCount()
                  << ", scalar HVP scratch bytes " << model.workspaceBytes() << '\n';
        Data x(2), d(2), g(2), h(2);
        measure(name+" scalar", s, samples, [&](Outputs& out) {
            for (Index i = 0; i < s.rows; ++i) {
                std::copy_n(s.inputs.data()+2*i, 2, x.data());
                std::copy_n(s.directions.data()+2*i, 2, d.data());
                out.values[i] = model.evaluate(w, x, d, g, h);
                std::copy_n(g.data(), 2, out.gradients.data()+2*i);
                std::copy_n(h.data(), 2, out.products.data()+2*i);
            }
        });
#ifdef AF_BENCH_ACCELERATION
        const af::HvpAccelerator packed(f, af::Backend::automatic, af::Compilation::jit);
        auto hw = packed.createWorkspace();
        std::cout << name << " packed HVP scratch bytes " << packed.workspaceBytes()
                  << ", native code bytes " << packed.codeBytes() << '\n';
        measure(name+" "+af::backendName(packed.backend()), s, samples, [&](Outputs& out) {
            packed.evaluate(hw, s.inputs, s.directions, s.rows, out.values, out.gradients, out.products);
        });
#endif
    }
    std::cout << "Call strip archives\nModel Bytes SaveUs LoadUs\n";
    for (bool custom : {false,true}) {
        const auto& a = results[custom];
        std::cout << (custom ? "Custom " : "Expanded ") << a.bytes << ' '
                  << std::setprecision(3) << a.save << ' ' << a.load << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) return 2;
    benchmark(smoke);
}
