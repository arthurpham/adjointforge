option(ADJOINTFORGE_ENABLE_SIMD "Build supported x86 SIMD kernels" ON)

find_package(Threads REQUIRED)
add_library(adjointforge_acceleration STATIC src/cpu.cpp src/acceleration.cpp src/parallel.cpp src/reduction.cpp src/cache.cpp src/hvp.cpp src/jvp.cpp src/tuning.cpp)
add_library(AdjointForge::Acceleration ALIAS adjointforge_acceleration)
target_link_libraries(adjointforge_acceleration PUBLIC adjointforge Threads::Threads)
# Do not merge the baseline and specialized translation units.
set_target_properties(adjointforge_acceleration PROPERTIES
    EXPORT_NAME Acceleration POSITION_INDEPENDENT_CODE ON
    UNITY_BUILD OFF INTERPROCEDURAL_OPTIMIZATION OFF)

if(MSVC)
    target_compile_options(adjointforge_acceleration PRIVATE /fp:strict)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    target_compile_options(adjointforge_acceleration PRIVATE -fno-fast-math -ffp-contract=off)
endif()

if(ADJOINTFORGE_ENABLE_SIMD)
    include(CheckCXXSourceCompiles)

    # Compile a representative instruction without running it. A driver
    # can define the feature macro but still reject the intrinsic or ABI.
    function(adjointforge_add_kernel name flag enabled)
        string(TOUPPER "${name}" upper)
        if(name STREQUAL "sse2")
            set(probe "const __m128d v = _mm_loadu_pd(p);
                _mm_storeu_pd(p, _mm_add_pd(v, v));")
        elseif(name STREQUAL "avx2")
            # Check the AVX2 integer addition used by vector logarithms.
            set(probe "const __m256i v = _mm256_castpd_si256(_mm256_loadu_pd(p));
                _mm256_storeu_pd(p, _mm256_castsi256_pd(_mm256_add_epi64(v, v)));")
        elseif(name STREQUAL "avx512")
            set(probe "const __m512d v = _mm512_loadu_pd(p);
                _mm512_storeu_pd(p, _mm512_add_pd(v, v));")
        else()
            message(FATAL_ERROR "Missing SIMD probe for ${name}")
        endif()
        set(result ADJOINTFORGE_COMPILES_${upper}_INTRINSICS)
        set(CMAKE_REQUIRED_FLAGS "${flag}")
        check_cxx_source_compiles("
            #include <immintrin.h>
            #if defined(_M_ARM64EC) || !(${enabled})
            #error Unsupported SIMD target
            #endif
            void add_lanes(double* p) { ${probe} }
            int main() { return 0; }
        " ${result})
        set(ADJOINTFORGE_CAN_BUILD_${upper} "${${result}}" PARENT_SCOPE)
        if(${result})
            target_sources(adjointforge_acceleration PRIVATE src/${name}.cpp)
            if(flag)
                set_property(SOURCE src/${name}.cpp APPEND PROPERTY COMPILE_OPTIONS "${flag}")
            endif()
            target_compile_definitions(adjointforge_acceleration PRIVATE AF_HAVE_${upper}=1)
        endif()
    endfunction()

    if(MSVC)
        if(CMAKE_SIZEOF_VOID_P EQUAL 4)
            adjointforge_add_kernel(sse2 /arch:SSE2 "defined(_M_IX86_FP) && _M_IX86_FP >= 2")
        else()
            adjointforge_add_kernel(sse2 "" "defined(_M_X64)")
        endif()
        adjointforge_add_kernel(avx2 /arch:AVX2 "defined(__AVX2__)")
        adjointforge_add_kernel(avx512 /arch:AVX512 "defined(__AVX512F__)")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        adjointforge_add_kernel(sse2 -msse2 "defined(__SSE2__)")
        adjointforge_add_kernel(avx2 -mavx2 "defined(__AVX2__)")
        adjointforge_add_kernel(avx512 -mavx512f "defined(__AVX512F__)")
    endif()
endif()

option(ADJOINTFORGE_ENABLE_JIT "Include the optional x86 native graph compiler" OFF)
if(ADJOINTFORGE_ENABLE_JIT)
    target_sources(adjointforge_acceleration PRIVATE src/native.cpp src/jit_memory.cpp)
    target_compile_definitions(adjointforge_acceleration PRIVATE AF_ENABLE_JIT=1)
endif()
