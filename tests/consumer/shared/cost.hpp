#pragma once

#include <cstddef>

// Host-owned interface. Keep library types, ownership of the session,
// generated code and C++ exceptions inside the shared object.
#if defined(_WIN32)
#if defined(COST_IMPLEMENTATION)
#define COST_API __declspec(dllexport)
#else
#define COST_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define COST_API __attribute__((visibility("default")))
#else
#define COST_API
#endif

struct CostSession;
struct CostInput { const double* data; std::size_t count; };
struct CostOutput { double* data; std::size_t count; };
enum class CostStatus : int { ok, invalid, numerical, allocation, failure };

extern "C" {
COST_API CostStatus cost_create(double coefficient, CostSession** result) noexcept;
COST_API void cost_destroy(CostSession* session) noexcept;
COST_API int cost_uses_jit(const CostSession* session) noexcept;

// Inputs and directions have two columns per scenario. All counts are
// numbers of doubles. Only one caller can use a session at a time.
COST_API CostStatus cost_batch(CostSession* session, std::size_t rows, CostInput inputs,
                               CostInput directions, CostOutput values, CostOutput gradients,
                               CostOutput products) noexcept;
}
#undef COST_API
