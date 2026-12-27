#include <adjointforge/cache.hpp>
#include <adjointforge/parallel.hpp>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace af = adjointforge;
using Index = std::size_t;
using Buffer = std::vector<double>;
constexpr Index callers = 4;
constexpr unsigned seed = 39179;
constexpr auto automatic = af::Backend::automatic;
constexpr auto jit = af::Compilation::jit;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

// A reusable C++17 barrier. A failed check or thread launch releases peers
// at any stage, preserving the original exception for the joining thread.
class Phases {
    std::mutex mutex;
    std::condition_variable changed;
    Index arrived = 0, generation = 0;
    std::exception_ptr failure;
public:
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        const auto current = generation;
        if (++arrived == callers) {
            arrived = 0;
            ++generation;
            changed.notify_all();
        } else {
            changed.wait(lock, [&] { return generation != current || failure; });
        }
        if (failure) std::rethrow_exception(failure);
    }

    void cancel(Index id, Index round) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failure) {
            failure = std::current_exception();
            std::cerr << "Caller " << id << ", round " << round << ", seed " << seed << '\n';
            changed.notify_all();
        }
    }

    void finish() const {
        if (failure) std::rethrow_exception(failure);
    }
};

af::Function model(double scale) {
    af::Recorder r;
    const auto x = r.input(), y = r.input();
    return r.finalize({x*y + y*y, x*y + scale*af::sqrt(x)});
}

struct Pools {
    af::ParallelEvaluator reverse;
    af::ParallelJvpEvaluator forward;
    af::ParallelHvpEvaluator second;
    af::ParallelSparseJacobian sparse;

    Pools(af::AcceleratorCache& cache, const af::Function& f)
        : reverse(cache.get(f, automatic, jit), 3, af::WorkspaceMode::valuesAndGradients, 1),
          forward(cache.getJvp(f, automatic, jit), 3, 1),
          second(cache.getHvp(f, automatic, jit), 3, 1),
          sparse(af::SparseJacobian(f), 2) {}
};

enum class Kind { reverse, forward, second, sparse };

// Small integers and powers of two make every expected result exact on
// all targets. The second output is singular only in reverse or tangent.
struct Batch {
    Index rows;
    Buffer inputs, directions;

    Batch(Index n, Index id, std::minstd_rand& rng) : rows(n), inputs(2*n), directions(2*n) {
        for (Index i = 0; i < rows; ++i) {
            inputs[2*i] = static_cast<double>(1u << (2*(rng()%4)));
            inputs[2*i+1] = static_cast<double>(32*id + rng()%31) - 16;
            directions[2*i] = 1 + static_cast<double>(rng()%4);
            directions[2*i+1] = static_cast<double>(rng()%11) - 5;
        }
    }

    template<class Run>
    void verify(Kind kind, double scale, Run run, Index valid) {
        const bool second = kind == Kind::second, sparse = kind == Kind::sparse;
        Buffer values((second ? 1 : 2)*rows, -99999);
        Buffer derivatives((sparse ? 4 : 2)*rows, -99999);
        Buffer products(second ? 2*rows : 0, -99999);
        const bool inject = valid < rows;
        const double saved = inject ? inputs[2*valid] : 0.0;
        if (inject) inputs[2*valid] = 0;
        bool failed = false;
        try { run(values, derivatives, products); }
        catch (const std::domain_error&) {
            if (!inject) throw;
            failed = true;
        }
        check(failed == inject, "Singular derivative was accepted");
        if (inject) inputs[2*valid] = saved;

        for (Index i = 0; i < rows; ++i) {
            const auto expect = [&](double actual, double wanted, const char* field) {
                if (i < valid ? actual == wanted : std::isnan(actual)) return;
                throw std::runtime_error(std::string(field) + " at row " + std::to_string(i) +
                    ", got " + std::to_string(actual) + ", expected " +
                    (i < valid ? std::to_string(wanted) : "NaN"));
            };
            const double x = inputs[2*i], y = inputs[2*i+1], s = std::sqrt(x);
            const double dx = directions[2*i], dy = directions[2*i+1];
            const double gx = y + scale/(2*s);
            if (!second) expect(values[2*i], x*y + y*y, "First value");
            expect(values[second ? i : 2*i+1], x*y + scale*s, "Second value");
            if (kind == Kind::forward) {
                expect(derivatives[2*i], y*dx + (x+2*y)*dy, "First JVP");
                expect(derivatives[2*i+1], gx*dx + x*dy, "Second JVP");
            } else {
                if (sparse) {
                    expect(derivatives[0], y, "CSR row 0 column 0");
                    expect(derivatives[1], x+2*y, "CSR row 0 column 1");
                }
                const auto k = sparse ? 2 : 2*i;
                expect(derivatives[k], gx, "Gradient x");
                expect(derivatives[k+1], x, "Gradient y");
                if (second) {
                    expect(products[2*i], dy - scale*dx/(4*s*s*s), "HVP x");
                    expect(products[2*i+1], dx, "HVP y");
                }
            }
        }
    }

    void shared(Pools& pools, Kind kind, Index valid) {
        verify(kind, 1, [&](Buffer& v, Buffer& g, Buffer& h) {
            switch (kind) {
            case Kind::reverse: pools.reverse.evaluate(inputs, rows, v, &g, 1); break;
            case Kind::forward: pools.forward.evaluate(inputs, directions, rows, v, g); break;
            case Kind::second: pools.second.evaluate(inputs, directions, rows, v, g, h, 1); break;
            case Kind::sparse: pools.sparse.evaluate(inputs, v, g); break;
            }
        }, valid);
    }
};

void exercise(Index id, Index rounds, Phases& phases, Pools& pools, af::AcceleratorCache& cache,
              const af::Function& f) {
    std::minstd_rand rng(seed + static_cast<unsigned>(id));
    Index round = 0;
    try {
        for (; round < rounds; ++round) {
            const auto kind = static_cast<Kind>(round%4);
            const auto n = kind == Kind::sparse ? 1u : 17u + rng()%61;
            Batch b(n, id, rng);
            phases.wait();
            // Everyone holds the same cold plan with a private workspace.
            const auto a = cache.get(f, automatic, jit);
            auto w = a.createWorkspace();
            phases.wait();
            // Two distinct kinds displace the first plan regardless of
            // lookup order. All three handles will outlive their entries.
            const auto j = cache.getJvp(f, automatic, jit);
            const auto h = cache.getHvp(f, automatic, jit);
            auto jw = j.createWorkspace();
            auto hw = h.createWorkspace();
            phases.wait();
            const auto full = cache.stats();
            check(full.entries == 2 && full.evictions == 1 && full.misses == 3 &&
                  full.hits == 3*(callers-1) && full.codeBytes == j.codeBytes()+h.codeBytes(),
                  "Concurrent mixed cache accounting");
            phases.wait();

            // Race clear with fresh program identities. Only per-snapshot
            // invariants hold here, since clear also resets the counters.
            if (id == round%callers) cache.clear();
            else cache.get(model(3 + static_cast<double>(id)), automatic, jit);
            const auto live = cache.stats();
            check(live.entries <= 2 && live.misses == live.entries+live.evictions &&
                  (live.entries || !live.codeBytes), "Inconsistent cache snapshot");

            // All callers contend for one pool. Rotate the failing caller,
            // then verify successful replay on the very same pool.
            if (id == (round/4)%callers) b.shared(pools, kind, rng()%n);
            b.shared(pools, kind, n);
            phases.wait();

            b.verify(Kind::reverse, 2, [&](Buffer& v, Buffer& g, Buffer&) {
                a.evaluate(w, b.inputs, n, v, &g, 1);
            }, n);
            b.verify(Kind::forward, 2, [&](Buffer& v, Buffer& t, Buffer&) {
                j.evaluate(jw, b.inputs, b.directions, n, v, t);
            }, n);
            b.verify(Kind::second, 2, [&](Buffer& v, Buffer& g, Buffer& p) {
                h.evaluate(hw, b.inputs, b.directions, n, v, g, p, 1);
            }, n);
            if (!id) cache.clear();
        }
    } catch (...) {
        phases.cancel(id, round);
    }
}

void run(Index rounds) {
    af::AcceleratorCache cache(2);
    Pools pools(cache, model(1));
    cache.clear(); // Only pools still own the original plans and program.
    const auto f = model(2);
    Phases phases;
    std::array<std::thread, callers> threads;
    try {
        for (Index id = 0; id < callers; ++id)
            threads[id] = std::thread([&, id] { exercise(id, rounds, phases, pools, cache, f); });
    } catch (...) {
        phases.cancel(callers, 0);
    }
    for (auto& thread : threads)
        if (thread.joinable()) thread.join();
    phases.finish();
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--stress")) {
            std::cerr << "Usage: concurrency_stress [--stress]\n";
            return 2;
        }
        const Index rounds = argc == 2 ? 512 : 16;
        run(rounds);
        std::cout << callers << " callers completed " << rounds << " rounds\n";
    } catch (const std::exception& e) {
        std::cerr << "Concurrency test failed: " << e.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "Concurrency test caught a non-standard exception\n";
        return 1;
    }
}
