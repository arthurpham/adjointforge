#include <adjointforge/compact.hpp>
#include <cmath>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace af = adjointforge;
using Buffer = std::vector<double>;
using Invalid = std::invalid_argument;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected compact JVP exception");
}

void chain() {
    af::Recorder r;
    const auto x = r.input();
    auto y = af::fma(x, x, x);
    for (unsigned i = 0; i < 100000; ++i) y = -y;
    const auto f = r.finalize({y, y});
    const af::ValuePlan p(f);
    check(p.jvpWorkspaceBytes() == 2*sizeof(double), "Unnecessary tangent storage");
    check(p.mappingBytes() == f.nodeCount(), "Wide map for a single live slot");
    auto w = p.createJvpWorkspace();
    Buffer values(2), changes(2);
    p.evaluateJvp(w, {3}, {-2}, values, changes);
    check(values == Buffer{12, 12} && changes == Buffer{-14, -14}, "Overwritten FMA operand");
}

void paths() {
    af::Recorder r;
    const auto x = r.input(), y = r.input(), root = af::sqrt(x), z = root + 1.0;
    const auto f = r.finalize({af::select(y > root, y*y, root),
        (af::min)(y, z), (af::max)(y, root), z-z, z/z, af::atan2(z,z)});
    const af::ValuePlan p(f);
    check(p.jvpWorkspaceBytes() == 2*p.workspaceBytes() + (f.nodeCount()+7)/8 + 1, "Path storage");
    auto run = [p](double d) {
        auto w = p.createJvpWorkspace();
        Buffer out(6), changes(6);
        for (int i = 0; i < 30; ++i) {
            // The first operand wins the minimum tie. The comparison and
            // identical-operand cancellations need no root derivative.
            p.evaluateJvp(w, {0, 1}, {1, d}, out, changes);
            check(changes == Buffer{2*d, d, d, 0, 0, 0}, "Unused root derivative");
            p.evaluateJvp(w, {4, 1}, {4, d}, out, changes);
            check(changes == Buffer{1, d, 1, 0, 0, 0}, "Stale branch selection");
            rejects<std::domain_error>([&] { p.evaluateJvp(w, {0, -1}, {1, d}, out, changes); });
            for (double t : changes) check(std::isnan(t), "Singular tangent survived");
            for (double t : out) check(std::isnan(t), "Partial primal survived");
            p.evaluateJvp(w, {0, -1}, {0, d}, out, changes);
            check(changes == Buffer{0, d, 0, 0, 0, 0}, "Zero direction through a root");
        }
    };
    auto other = std::async(std::launch::async, run, 2.0);
    run(-3.0);
    other.get();
}

void buffers() {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    const auto f = r.finalize({x*y, x+y});
    const af::ValuePlan p(f), copy = p;
    auto foreign = af::ValuePlan(f).createJvpWorkspace();
    auto moved = copy.createJvpWorkspace();
    auto w = std::move(moved);
    Buffer input{1, 2}, step{3, 4}, output{5, 6}, delta{7, 8};
    rejects<Invalid>([&] { p.evaluateJvp(foreign, input, step, output, delta); });
    rejects<Invalid>([&] { p.evaluateJvp(moved, input, step, output, delta); });
    rejects<Invalid>([&] { p.evaluateJvp(w, input, {1}, output, delta); });
    rejects<Invalid>([&] { p.evaluateJvp(w, input, step, output, output); });
    rejects<Invalid>([&] { p.evaluateJvp(w, input, step, step, delta); });
    rejects<Invalid>([&] { p.evaluateJvp(w, input, step, output, input); });
    check(input == Buffer{1,2} && step == Buffer{3,4} && output == Buffer{5,6}
          && delta == Buffer{7,8}, "Vector preflight");

    Buffer data{99, 1, 2, 3, 4, 5, 6, 7, 8, 99};
    const auto before = data;
    auto a = data.data()+1;
    const af::BatchView view{2, {a, 4}, {a+4, 4}};
    p.evaluateBatchJvp(w, {0, {}, {}}, {}, {});
    rejects<Invalid>([&] { p.evaluateBatchJvp(w, view, {a, 4}, {a+3, 4}); });
    rejects<Invalid>([&] { p.evaluateBatchJvp(w, view, {a+1, 4}, {a+2, 4}); });
    rejects<Invalid>([&] { p.evaluateBatchJvp(w, view, {a, 4}, {a, 3}); });
    rejects<Invalid>([&] { p.evaluateBatchJvp(w, view, {nullptr, 4}, {a, 4}); });
    rejects<std::length_error>([&] {
        p.evaluateBatchJvp(w, {(std::numeric_limits<std::size_t>::max)(), {}, {}}, {}, {});
    });
    check(data == before, "Raw buffer preflight");
    Buffer changes(4);
    p.evaluateBatchJvp(w, view, view.inputs, {changes.data(), changes.size()});
    check(data == Buffer{99, 1, 2, 3, 4, 2, 3, 12, 7, 99} && changes == Buffer{4, 3, 24, 7},
          "Aliased read-only buffers");
}

void failures() {
    af::Recorder r;
    const auto x = r.input();
    const auto y = r.input();
    const af::ValuePlan p(r.finalize({x*x, af::sqrt(y)}));
    auto w = p.createJvpWorkspace();
    Buffer out(6), d(6);
    auto call = [&](double second, double direction) {
        p.evaluateBatchJvp(w, {2,4, 3,second, 4,1}, {2,4, direction,1, 2,2}, 3, out, d);
    };
    auto suffix = [&] {
        check(out[0] == 4 && out[1] == 2 && d[0] == 8 && d[1] == 1, "Valid prefix");
        for (unsigned i = 2; i < 6; ++i)
            check(std::isnan(out[i]) && std::isnan(d[i]), "Stale suffix");
    };
    rejects<std::overflow_error>([&] { call(1, 1e308); });
    suffix();
    // Complete primal validation precedes a derivative overflow.
    rejects<std::domain_error>([&] { call(-1, 1e308); });
    suffix();
    rejects<std::domain_error>([&] { call(1, std::numeric_limits<double>::infinity()); });
    suffix();
    call(1, 2);
    check(out == Buffer{4,2,9,1,16,1} && d == Buffer{8,1,12,0.5,16,1}, "Recovery");
}

void constants() {
    af::Recorder r;
    const af::ValuePlan p(r.finalize({-0.0, 7.0}));
    auto w = p.createJvpWorkspace();
    Buffer out(4), d(4, 9.0);
    p.evaluateBatchJvp(w, {}, {}, 2, out, d);
    check(std::signbit(out[0]) && out[3] == 7 && d == Buffer(4, 0.0), "Constant JVP");
}
} // namespace

int main() {
    chain();
    paths();
    buffers();
    failures();
    constants();
}
