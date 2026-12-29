#pragma once

#include <adjointforge/adjointforge.hpp>
#include <adjointforge/parallel.hpp>
#include "../process_peak.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace finance {
namespace af = adjointforge;
using Size = std::size_t;
using Buffer = std::vector<double>;
using Clock = std::chrono::steady_clock;

struct Config {
    std::string_view scenario, method;
    Size workers;
    bool smoke = false, audit = false;

    bool adjoint() const {
        return method == "scalar" || method == "simd" || method == "jit" || method == "vector";
    }
    bool derivatives() const { return method != "price"; }
};

inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

inline void requireClose(const char* label, double actual, double expected, double absTol,
                         double relTol = 0.0) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual-expected) > absTol + relTol*std::abs(expected)) {
        std::ostringstream error;
        error << std::setprecision(17) << label << " expected " << expected << ", got " << actual;
        throw std::runtime_error(error.str());
    }
}

inline void arrayJson(const Buffer& data) {
    std::cout << '[';
    for (Size i = 0; i < data.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << data[i];
    }
    std::cout << ']';
}

inline double checksum(const Buffer& results) {
    double sum = 0;
    for (Size i = 0; i < results.size(); ++i)
        sum += results[i]*(1.0 + static_cast<double>(i%127)/128.0);
    if (!std::isfinite(sum)) throw std::runtime_error("Missing or non-finite result");
    return sum;
}

// Each process measures one model, method and pool size. Record the high-water
// mark before building any independent reference or formatting the JSON.
struct Report {
    const Config config;
    const Size rows;
    Buffer values, risks;
    Size nodes = 0, width = 1;
    const char* backend = "double";
    bool compiled = false;
    std::uint64_t workspace = 0, code = 0, mapping = 0, peak = 0;
    double setup = 0, first = 0, valueSum = 0, riskSum = 0;
    Buffer samples;
    Size valueChecks = 0, riskChecks = 0;
    double maxValueError = 0, maxRiskError = 0;

    Report(Config c, Size count, Size outputs, Size sensitivities)
        : config(c), rows(count), values(outputs), risks(c.derivatives() ? sensitivities : 0) {}

    af::Accelerator plan(const af::Function& graph) {
        const auto method = config.method;
        const auto target = method == "scalar" ? af::Backend::scalar : af::Backend::automatic;
        const auto mode = method == "jit" || method == "vector" ?
            af::Compilation::jit : af::Compilation::interpret;
        const auto math = method == "vector" ? af::MathMode::vectorMath : af::MathMode::standard;
        const af::Accelerator result(graph, target, mode, math);
        nodes = graph.nodeCount();
        backend = af::backendName(result.backend());
        width = result.width();
        compiled = result.compiled();
#ifdef AF_EXPECT_JIT
        if (mode == af::Compilation::jit && !compiled)
            throw std::runtime_error("Expected native compilation");
#endif
        code = result.codeBytes();
        mapping = result.mappingBytes();
        return result;
    }

    template<class Run>
    void measure(Clock::time_point start, Run run) {
        setup = elapsed(start);
        samples.resize(config.smoke || config.audit ? 1 : 5);
        for (Size i = 0; i <= samples.size(); ++i) {
            const double unset = std::numeric_limits<double>::quiet_NaN();
            std::fill(values.begin(), values.end(), unset);
            std::fill(risks.begin(), risks.end(), unset);
            const auto begin = Clock::now();
            run();
            const double ms = elapsed(begin);
            const double pv = checksum(values), sens = checksum(risks);
            if (i == 0) {
                first = ms;
                valueSum = pv;
                riskSum = sens;
            } else {
                if (pv != valueSum || sens != riskSum)
                    throw std::runtime_error("Repeated measurements disagree");
                samples[i-1] = ms;
            }
        }
        peak = benchmark::peakBytes();
    }

    void checkValue(Size index, double expected, double absTol, double relTol = 0) {
        requireClose("Value", values.at(index), expected, absTol, relTol);
        ++valueChecks;
        maxValueError = std::max(maxValueError, std::abs(values[index]-expected));
    }
    void checkRisk(Size index, double expected, double absTol, double relTol = 0) {
        requireClose("Sensitivity", risks.at(index), expected, absTol, relTol);
        ++riskChecks;
        maxRiskError = std::max(maxRiskError, std::abs(risks[index]-expected));
    }

    void emit(const Buffer& market, const Buffer& extra = {}) const {
        if (valueChecks != values.size() || (!risks.empty() && !riskChecks))
            throw std::runtime_error("Incomplete benchmark validation");
        auto sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        std::cout << std::setprecision(17)
                  << R"({"suite":"finance","case":")" << config.scenario
                  << R"(","method":")" << config.method
                  << R"(","backend":")" << backend << '"'
                  << R"(,"compiled":)" << (compiled ? "true" : "false")
                  << R"(,"smoke":)" << (config.smoke ? "true" : "false")
                  << R"(,"workers":)" << config.workers << R"(,"width":)" << width
                  << R"(,"rows":)" << rows << R"(,"nodes":)" << nodes
                  << R"(,"workspace_bytes":)" << workspace << R"(,"code_bytes":)" << code
                  << R"(,"map_bytes":)" << mapping << R"(,"peak_bytes":)" << peak
                  << R"(,"setup_ms":)" << setup << R"(,"first_ms":)" << first
                  << R"(,"median_ms":)" << sorted[sorted.size()/2] << R"(,"samples_ms":)";
        arrayJson(samples);
        std::cout << R"(,"values_count":)" << values.size() << R"(,"risks_count":)" << risks.size()
                  << R"(,"value_sum":)" << valueSum << R"(,"risk_sum":)" << riskSum
                  << R"(,"value_checks":)" << valueChecks << R"(,"risk_checks":)" << riskChecks
                  << R"(,"max_value_error":)" << maxValueError << R"(,"max_risk_error":)" << maxRiskError;
        if (config.audit) {
            checksum(market);
            checksum(extra);
            std::cout << R"(,"market":)";
            arrayJson(market);
            std::cout << R"(,"values":)";
            arrayJson(values);
            std::cout << R"(,"risks":)";
            arrayJson(risks);
            std::cout << R"(,"extra":)";
            arrayJson(extra);
        }
        std::cout << "}\n";
    }
};

inline std::vector<af::Scalar> inputs(af::Recorder& recorder, Size count) {
    std::vector<af::Scalar> variables(count);
    for (auto& x : variables) x = recorder.input();
    return variables;
}
} // namespace finance
