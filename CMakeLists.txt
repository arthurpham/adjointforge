cmake_minimum_required(VERSION 3.16)
project(AdjointForge VERSION 0.1.0 LANGUAGES CXX)

add_library(adjointforge INTERFACE)
add_library(AdjointForge::AdjointForge ALIAS adjointforge)
set_target_properties(adjointforge PROPERTIES EXPORT_NAME AdjointForge)
target_compile_features(adjointforge INTERFACE cxx_std_17)
target_include_directories(adjointforge INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")

option(ADJOINTFORGE_BUILD_ACCELERATION "Build optional runtime-dispatched batch execution" OFF)
if(ADJOINTFORGE_BUILD_ACCELERATION)
    include(cmake/Acceleration.cmake)
endif()

# Embedding the source adds no tests or installation rules.
if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    return()
endif()

set(ADJOINTFORGE_SOURCE_REVISION "" CACHE STRING "Full Git commit ID of the packaged source, if known")
if(NOT ADJOINTFORGE_SOURCE_REVISION STREQUAL "")
    string(LENGTH "${ADJOINTFORGE_SOURCE_REVISION}" revision_length)
    if(NOT ADJOINTFORGE_SOURCE_REVISION MATCHES "^[0-9a-fA-F]+$" OR
       NOT (revision_length EQUAL 40 OR revision_length EQUAL 64))
        message(FATAL_ERROR "ADJOINTFORGE_SOURCE_REVISION must be a full hexadecimal Git commit ID")
    endif()
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/AdjointForge")

install(TARGETS adjointforge EXPORT AdjointForgeTargets
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
if(ADJOINTFORGE_BUILD_ACCELERATION)
    install(TARGETS adjointforge_acceleration EXPORT AdjointForgeTargets
            ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
install(DIRECTORY include/adjointforge DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/AdjointForge")
install(EXPORT AdjointForgeTargets NAMESPACE AdjointForge:: DESTINATION "${package_dir}")

set(adjointforge_has_jit OFF)
if(ADJOINTFORGE_BUILD_ACCELERATION AND ADJOINTFORGE_ENABLE_JIT AND
   ADJOINTFORGE_ENABLE_SIMD AND ADJOINTFORGE_CAN_BUILD_SSE2 AND
   (WIN32 OR (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SIZEOF_VOID_P EQUAL 8)))
    set(adjointforge_has_jit ON)
endif()
if(ADJOINTFORGE_BUILD_ACCELERATION)
    include(cmake/BinaryInfo.cmake)
endif()
configure_package_config_file(cmake/AdjointForgeConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/AdjointForgeConfig.cmake"
    INSTALL_DESTINATION "${package_dir}")
set(version_arch ARCH_INDEPENDENT)
if(ADJOINTFORGE_BUILD_ACCELERATION)
    unset(version_arch)
endif()
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/AdjointForgeConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion ${version_arch})
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/AdjointForgeConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/AdjointForgeConfigVersion.cmake"
    DESTINATION "${package_dir}")

include(CTest)
if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    option(ADJOINTFORGE_EXTENDED_TESTS "Run longer concurrency and large graph tests" OFF)
    function(adjointforge_add_test target)
        add_executable(${target} ${ARGN})
        target_link_libraries(${target} PRIVATE AdjointForge::AdjointForge Threads::Threads)
        set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF CXX_STANDARD 17)
        if(DEFINED EXPECTED_BITS)
            target_compile_definitions(${target} PRIVATE EXPECTED_BITS=${EXPECTED_BITS})
        endif()
        add_test(NAME ${target} COMMAND ${target})
    endfunction()

    adjointforge_add_test(adjointforge_tests tests/test.cpp)
    adjointforge_add_test(contracts tests/contracts.cpp)
    adjointforge_add_test(replay tests/replay.cpp)
    adjointforge_add_test(allocations tests/allocations.cpp)
    adjointforge_add_test(unary tests/unary.cpp)
    adjointforge_add_test(option_risk tests/black_scholes.cpp)
    adjointforge_add_test(binary_math tests/binary.cpp)
    adjointforge_add_test(selection tests/selection.cpp)
    adjointforge_add_test(batch tests/batch.cpp)
    adjointforge_add_test(randomized tests/randomized.cpp)
    adjointforge_add_test(optimization tests/optimization.cpp)
    adjointforge_add_test(serialization tests/serialization.cpp)
    adjointforge_add_test(registry tests/registry.cpp)
    adjointforge_add_test(curvature tests/curvature.cpp)
    adjointforge_add_test(second_order tests/second_order.cpp)
    adjointforge_add_test(passive tests/passive.cpp)
    adjointforge_add_test(jacobian tests/jacobian.cpp)
    adjointforge_add_test(sparse tests/sparse.cpp)
    adjointforge_add_test(jvp tests/jvp.cpp)
    adjointforge_add_test(custom tests/custom.cpp)
    adjointforge_add_test(check_derivatives tests/check_derivatives.cpp)
    adjointforge_add_test(composition tests/composition.cpp)
    adjointforge_add_test(finish tests/finish.cpp)
    adjointforge_add_test(compact tests/compact.cpp)
    adjointforge_add_test(compact_random tests/compact_random.cpp)
    adjointforge_add_test(compact_jvp tests/compact_jvp.cpp)
    adjointforge_add_test(checkpoint tests/checkpoint.cpp)
    adjointforge_add_test(checkpoint_hvp tests/checkpoint_hvp.cpp)
    adjointforge_add_test(checkpoint_matrices tests/checkpoint_matrices.cpp)
    adjointforge_add_test(storage tests/storage.cpp)
    adjointforge_add_test(buffer_views tests/buffers.cpp)
    adjointforge_add_test(vjp_batch tests/vjp_batch.cpp)
    adjointforge_add_test(value_workspace tests/value_workspace.cpp)
    if(ADJOINTFORGE_BUILD_ACCELERATION)
        target_compile_definitions(buffer_views PRIVATE AF_TEST_ACCELERATION=1)
        target_link_libraries(buffer_views PRIVATE AdjointForge::Acceleration)
        target_compile_definitions(vjp_batch PRIVATE AF_TEST_ACCELERATION=1)
        target_link_libraries(vjp_batch PRIVATE AdjointForge::Acceleration)
        target_compile_definitions(value_workspace PRIVATE AF_TEST_ACCELERATION=1)
        target_link_libraries(value_workspace PRIVATE AdjointForge::Acceleration)
        target_compile_definitions(allocations PRIVATE AF_TEST_ACCELERATION=1)
        target_link_libraries(allocations PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(tuning tests/tuning.cpp)
        target_link_libraries(tuning PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(jvp_batch tests/jvp_batch.cpp)
        target_link_libraries(jvp_batch PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(dense tests/dense.cpp)
        target_link_libraries(dense PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(vector_math tests/vector_math.cpp)
        adjointforge_add_test(vector_exp tests/vector_exp.cpp)
        target_link_libraries(vector_math PRIVATE AdjointForge::Acceleration)
        target_link_libraries(vector_exp PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(fused_native tests/fused_native.cpp)
        target_link_libraries(fused_native PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(hvp_math tests/hvp_math.cpp)
        target_link_libraries(hvp_math PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(hvp_contract tests/hvp_contract.cpp)
        target_link_libraries(hvp_contract PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(tiles tests/tiles.cpp)
        target_link_libraries(tiles PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(plan_cache tests/cache.cpp)
        target_link_libraries(plan_cache PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(repeated_state tests/repeated.cpp)
        target_link_libraries(repeated_state PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(shared_sweeps tests/shared_sweeps.cpp)
        target_link_libraries(shared_sweeps PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(hvp_cache tests/hvp_cache.cpp)
        target_link_libraries(hvp_cache PRIVATE AdjointForge::Acceleration)
        set_tests_properties(plan_cache hvp_cache PROPERTIES TIMEOUT 90)
        if(ADJOINTFORGE_ENABLE_SIMD AND ADJOINTFORGE_CAN_BUILD_SSE2 AND NOT CMAKE_CROSSCOMPILING)
            add_test(NAME simd_probe COMMAND "${CMAKE_COMMAND}"
                -S "${CMAKE_CURRENT_SOURCE_DIR}/tests/simd_probe"
                -B "${CMAKE_CURRENT_BINARY_DIR}/simd_probe"
                -G "${CMAKE_GENERATOR}"
                "-DCMAKE_GENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
                "-DCMAKE_GENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
                "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
        endif()
        adjointforge_add_test(cpu_detection tests/cpu.cpp)
        target_include_directories(cpu_detection PRIVATE src)
        target_link_libraries(cpu_detection PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(custom_acceleration tests/custom_acceleration.cpp)
        target_link_libraries(custom_acceleration PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(reverse_slots tests/reverse_slots.cpp)
        target_link_libraries(reverse_slots PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(scratch_reuse tests/scratch_reuse.cpp)
        target_link_libraries(scratch_reuse PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(accelerated_graphs tests/accelerated_graphs.cpp)
        target_link_libraries(accelerated_graphs PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(jit tests/jit.cpp)
        target_link_libraries(jit PRIVATE AdjointForge::Acceleration)
        option(ADJOINTFORGE_REQUIRE_JIT_TEST "Require native code generation on this runner" OFF)
        if(ADJOINTFORGE_REQUIRE_JIT_TEST)
            target_compile_definitions(jit PRIVATE AF_EXPECT_JIT=1)
            target_compile_definitions(repeated_state PRIVATE AF_EXPECT_JIT=1)
        elseif(ADJOINTFORGE_ENABLE_JIT)
            target_compile_definitions(jit PRIVATE AF_ALLOW_JIT=1)
        endif()
        include(tests/jit_memory.cmake)
        adjointforge_add_test(parallel_compact tests/parallel_compact.cpp)
        target_link_libraries(parallel_compact PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(compact_aggregation tests/aggregation.cpp)
        target_link_libraries(compact_aggregation PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(loop_reduction tests/reduction.cpp)
        target_link_libraries(loop_reduction PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(worker_dispatch tests/worker_dispatch.cpp)
        target_include_directories(worker_dispatch PRIVATE src)
        target_link_libraries(worker_dispatch PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(parallel_batch tests/parallel.cpp)
        target_link_libraries(parallel_batch PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(parallel_sparse tests/parallel_sparse.cpp)
        target_link_libraries(parallel_sparse PRIVATE AdjointForge::Acceleration)
        adjointforge_add_test(parallel_hvp tests/parallel_hvp.cpp)
        target_link_libraries(parallel_hvp PRIVATE AdjointForge::Acceleration)
        set_tests_properties(compact_aggregation loop_reduction parallel_compact worker_dispatch parallel_batch parallel_hvp parallel_sparse jvp_batch PROPERTIES TIMEOUT 90)
        adjointforge_add_test(concurrency_stress tests/concurrency_stress.cpp)
        target_link_libraries(concurrency_stress PRIVATE AdjointForge::Acceleration)
        set_tests_properties(concurrency_stress PROPERTIES TIMEOUT 90)
        set(concurrency_tests
            replay checkpoint compact compact_jvp custom_acceleration composition registry second_order sparse
            hvp_contract plan_cache hvp_cache shared_sweeps reverse_slots scratch_reuse
            compact_aggregation loop_reduction parallel_compact worker_dispatch parallel_batch parallel_hvp parallel_sparse jvp_batch jit concurrency_stress)
        if(TARGET jit_denied)
            list(APPEND concurrency_tests jit_denied)
        endif()
        set_tests_properties(${concurrency_tests} PROPERTIES LABELS concurrency)
        add_custom_target(adjointforge_concurrency_tests DEPENDS ${concurrency_tests})
        if(ADJOINTFORGE_EXTENDED_TESTS)
            add_test(NAME concurrency_extended COMMAND concurrency_stress --stress)
            set_tests_properties(concurrency_extended PROPERTIES LABELS "concurrency;stress" TIMEOUT 240)
        endif()
        adjointforge_add_test(accelerated_batch tests/acceleration.cpp)
        target_link_libraries(accelerated_batch PRIVATE AdjointForge::Acceleration)
    endif()
    if(WIN32)
        adjointforge_add_test(windows_headers tests/windows_headers.cpp)
    endif()
endif()

option(ADJOINTFORGE_BUILD_EXAMPLES "Build pricing examples" OFF)
option(ADJOINTFORGE_BUILD_BENCHMARKS "Build performance benchmarks" OFF)
if(ADJOINTFORGE_BUILD_ACCELERATION AND (ADJOINTFORGE_BUILD_EXAMPLES OR ADJOINTFORGE_BUILD_BENCHMARKS))
    add_executable(adjointforge_repeated examples/repeated.cpp)
    target_link_libraries(adjointforge_repeated PRIVATE AdjointForge::Acceleration)
endif()

if(ADJOINTFORGE_BUILD_EXAMPLES)
    add_executable(adjointforge_options examples/black_scholes.cpp)
    target_link_libraries(adjointforge_options PRIVATE AdjointForge::AdjointForge)
    add_executable(adjointforge_check_option examples/check_derivatives.cpp)
    target_link_libraries(adjointforge_check_option PRIVATE AdjointForge::AdjointForge)
    add_executable(adjointforge_projection examples/large_graph.cpp)
    target_link_libraries(adjointforge_projection PRIVATE AdjointForge::AdjointForge)
    if(BUILD_TESTING)
        add_test(NAME check_option_partials COMMAND adjointforge_check_option)
        add_test(NAME projection_transfer COMMAND adjointforge_projection --smoke)
        add_test(NAME projection_snapshot COMMAND adjointforge_projection --smoke --snapshot)
        if(ADJOINTFORGE_EXTENDED_TESTS)
            add_test(NAME projection_large COMMAND adjointforge_projection --large)
            set_tests_properties(projection_large PROPERTIES LABELS stress TIMEOUT 240)
        endif()
    endif()
    if(ADJOINTFORGE_BUILD_ACCELERATION)
        add_subdirectory(examples/portfolio)
        if(BUILD_TESTING)
            add_test(NAME repeated_projection COMMAND adjointforge_repeated --smoke)
            add_test(NAME repeated_interpreted COMMAND adjointforge_repeated --smoke --interpret)
            if(ADJOINTFORGE_EXTENDED_TESTS)
                add_test(NAME repeated_large COMMAND adjointforge_repeated --large)
                set_tests_properties(repeated_large PROPERTIES LABELS stress TIMEOUT 240)
            endif()
        endif()
    endif()
endif()

if(ADJOINTFORGE_BUILD_BENCHMARKS)
    if(ADJOINTFORGE_BUILD_ACCELERATION)
        add_executable(adjointforge_jit_compile_benchmark benchmarks/jit_compile.cpp)
        target_link_libraries(adjointforge_jit_compile_benchmark PRIVATE AdjointForge::Acceleration)
        if(ADJOINTFORGE_REQUIRE_JIT_TEST)
            target_compile_definitions(adjointforge_jit_compile_benchmark PRIVATE AF_EXPECT_JIT=1)
        endif()
        add_executable(adjointforge_parallel_sparse_benchmark benchmarks/parallel_sparse.cpp)
        target_link_libraries(adjointforge_parallel_sparse_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_vector_math_benchmark benchmarks/vector_math.cpp)
        add_executable(adjointforge_vector_exp_benchmark benchmarks/vector_exp.cpp)
        target_link_libraries(adjointforge_vector_math_benchmark PRIVATE AdjointForge::Acceleration)
        target_link_libraries(adjointforge_vector_exp_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_fused_benchmark benchmarks/fused.cpp)
        target_link_libraries(adjointforge_fused_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_tuning_benchmark benchmarks/tuning.cpp)
        target_link_libraries(adjointforge_tuning_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_jvp_benchmark benchmarks/jvp.cpp)
        target_link_libraries(adjointforge_jvp_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_dense_benchmark benchmarks/dense.cpp)
        target_link_libraries(adjointforge_dense_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_hvp_benchmark benchmarks/hvp.cpp)
        target_link_libraries(adjointforge_hvp_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_wide_benchmark benchmarks/tiles.cpp)
        target_link_libraries(adjointforge_wide_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_transform_benchmark benchmarks/transforms.cpp)
        target_link_libraries(adjointforge_transform_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_workers_benchmark benchmarks/workers.cpp)
        target_link_libraries(adjointforge_workers_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_bursts_benchmark benchmarks/bursts.cpp)
        target_link_libraries(adjointforge_bursts_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_finance_benchmark benchmarks/finance/main.cpp)
        target_link_libraries(adjointforge_finance_benchmark PRIVATE AdjointForge::Acceleration)
        if(ADJOINTFORGE_REQUIRE_JIT_TEST)
            target_compile_definitions(adjointforge_finance_benchmark PRIVATE AF_EXPECT_JIT=1)
        endif()
        set(finance_commands COMMAND ${CMAKE_COMMAND} -E echo "Financial workloads, fresh processes")
        foreach(scenario IN ITEMS curves calibration cva bermudan portfolio)
            if(scenario STREQUAL "calibration")
                set(control analytic)
            else()
                set(control price)
            endif()
            # Run each case in a fresh process for independent peak readings.
            list(APPEND finance_commands
                COMMAND adjointforge_finance_benchmark ${scenario} ${control} 1
                COMMAND adjointforge_finance_benchmark ${scenario} bumps 1
                COMMAND adjointforge_finance_benchmark ${scenario} jit 1
                COMMAND adjointforge_finance_benchmark ${scenario} jit 4
                COMMAND adjointforge_finance_benchmark ${scenario} vector 1
                COMMAND adjointforge_finance_benchmark ${scenario} vector 4)
            if(BUILD_TESTING)
                foreach(method IN ITEMS ${control} bumps scalar jit)
                    add_test(NAME finance_${scenario}_${method}
                        COMMAND adjointforge_finance_benchmark ${scenario} ${method} 1 --smoke)
                endforeach()
                add_test(NAME finance_${scenario}_simd
                    COMMAND adjointforge_finance_benchmark ${scenario} simd 2 --smoke)
                add_test(NAME finance_${scenario}_vector
                    COMMAND adjointforge_finance_benchmark ${scenario} vector 4 --smoke --audit)
            endif()
        endforeach()
        list(APPEND finance_commands COMMAND ${CMAKE_COMMAND} -E echo "End financial workloads")
        add_custom_target(adjointforge_measure_finance ${finance_commands}
            DEPENDS adjointforge_finance_benchmark USES_TERMINAL VERBATIM)
        add_executable(adjointforge_peak_benchmark benchmarks/peak.cpp)
        target_link_libraries(adjointforge_peak_benchmark PRIVATE AdjointForge::Acceleration)
        if(WIN32)
            target_link_libraries(adjointforge_peak_benchmark PRIVATE psapi)
            target_link_libraries(adjointforge_finance_benchmark PRIVATE psapi)
        endif()
        add_executable(adjointforge_discount_exposure_benchmark benchmarks/discount_exposure.cpp)
        target_link_libraries(adjointforge_discount_exposure_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_packed_exposure_benchmark benchmarks/packed_exposure.cpp)
        target_link_libraries(adjointforge_packed_exposure_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_packed_reverse_benchmark benchmarks/packed_reverse.cpp)
        target_link_libraries(adjointforge_packed_reverse_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_aggregation_benchmark benchmarks/aggregation.cpp)
        target_link_libraries(adjointforge_aggregation_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_reduction_benchmark benchmarks/reduction.cpp)
        target_link_libraries(adjointforge_reduction_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_monte_carlo_benchmark benchmarks/monte_carlo.cpp)
        target_link_libraries(adjointforge_monte_carlo_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_cache_benchmark benchmarks/cache.cpp)
        target_link_libraries(adjointforge_cache_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_portfolio_benchmark benchmarks/portfolio.cpp)
        target_link_libraries(adjointforge_portfolio_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_parallel_benchmark benchmarks/parallel.cpp)
        target_link_libraries(adjointforge_parallel_benchmark PRIVATE AdjointForge::Acceleration)
        add_executable(adjointforge_acceleration_benchmark benchmarks/acceleration.cpp)
        target_link_libraries(adjointforge_acceleration_benchmark PRIVATE AdjointForge::Acceleration)
        if(BUILD_TESTING)
            add_test(NAME finance_bad_workers COMMAND adjointforge_finance_benchmark curves jit 0)
            add_test(NAME finance_bad_method COMMAND adjointforge_finance_benchmark calibration price 1)
            add_test(NAME finance_bad_control COMMAND adjointforge_finance_benchmark cva bumps 2)
            add_test(NAME finance_bad_flag COMMAND adjointforge_finance_benchmark bermudan jit 1 --typo)
            set_tests_properties(finance_bad_workers finance_bad_method finance_bad_control finance_bad_flag
                PROPERTIES WILL_FAIL TRUE)
            add_test(NAME jit_compile_validation COMMAND adjointforge_jit_compile_benchmark --smoke)
            add_test(NAME jit_compile_sizes_validation COMMAND adjointforge_jit_compile_benchmark --sizes --smoke)
            add_test(NAME jit_compile_repeated_validation COMMAND adjointforge_jit_compile_benchmark --repeated --smoke)
            add_test(NAME parallel_sparse_validation COMMAND adjointforge_parallel_sparse_benchmark --smoke)
            add_test(NAME vector_math_validation COMMAND adjointforge_vector_math_benchmark --smoke)
            add_test(NAME vector_math_wide_validation COMMAND adjointforge_vector_math_benchmark --wide --smoke)
            add_test(NAME vector_exp_validation COMMAND adjointforge_vector_exp_benchmark --smoke)
            add_test(NAME fused_validation COMMAND adjointforge_fused_benchmark --smoke)
            add_test(NAME fused_repeated_validation COMMAND adjointforge_fused_benchmark --repeated --smoke)
            add_test(NAME tuning_validation COMMAND adjointforge_tuning_benchmark --smoke)
            add_test(NAME jvp_validation COMMAND adjointforge_jvp_benchmark --smoke)
            add_test(NAME dense_validation COMMAND adjointforge_dense_benchmark --smoke)
            add_test(NAME hvp_validation COMMAND adjointforge_hvp_benchmark --smoke)
            add_test(NAME wide_validation COMMAND adjointforge_wide_benchmark --smoke)
            add_test(NAME transform_validation COMMAND adjointforge_transform_benchmark --smoke)
            add_test(NAME workers_validation COMMAND adjointforge_workers_benchmark --smoke)
            add_test(NAME bursts_validation COMMAND adjointforge_bursts_benchmark --smoke)
            foreach(operation IN ITEMS values reverse jvp hvp compile ramp)
                add_test(NAME peak_${operation}_validation COMMAND adjointforge_peak_benchmark ${operation} 4 --smoke)
            endforeach()
            add_test(NAME discount_exposure_validation COMMAND adjointforge_discount_exposure_benchmark --smoke)
            add_test(NAME uneven_exposure_validation COMMAND adjointforge_discount_exposure_benchmark --uneven --smoke)
            add_test(NAME scaled_discount_validation COMMAND adjointforge_discount_exposure_benchmark --scaled --smoke)
            add_test(NAME exposure_scaling_validation COMMAND adjointforge_discount_exposure_benchmark --uneven --sweep --smoke)
            add_test(NAME wide_discount_validation COMMAND adjointforge_discount_exposure_benchmark --sweep --wide --smoke)
            add_test(NAME wide_scaled_validation COMMAND adjointforge_discount_exposure_benchmark --uneven --wide --scaled --smoke)
            add_test(NAME packed_exposure_validation COMMAND adjointforge_packed_exposure_benchmark --smoke)
            add_test(NAME packed_ratios_validation COMMAND adjointforge_packed_exposure_benchmark --ratios --smoke)
            add_test(NAME packed_sums_validation COMMAND adjointforge_packed_reverse_benchmark --sums --smoke)
            add_test(NAME packed_mixed_validation COMMAND adjointforge_packed_reverse_benchmark --mixed --smoke)
            add_test(NAME packed_coupons_validation COMMAND adjointforge_packed_reverse_benchmark --coupons --smoke)
            add_test(NAME packed_pairs_validation COMMAND adjointforge_packed_reverse_benchmark --pairs --smoke)
            add_test(NAME packed_ladder_validation COMMAND adjointforge_packed_reverse_benchmark --ladder --smoke)
            add_test(NAME packed_reverse_validation COMMAND adjointforge_packed_reverse_benchmark --smoke)
            add_test(NAME aggregation_validation COMMAND adjointforge_aggregation_benchmark --smoke)
            add_test(NAME reduction_validation COMMAND adjointforge_reduction_benchmark --smoke)
            add_test(NAME monte_carlo_validation COMMAND adjointforge_monte_carlo_benchmark --smoke)
            add_test(NAME cache_validation COMMAND adjointforge_cache_benchmark --smoke)
            add_test(NAME acceleration_validation COMMAND adjointforge_acceleration_benchmark 2)
            add_test(NAME portfolio_validation COMMAND adjointforge_portfolio_benchmark --smoke)
            add_test(NAME parallel_validation COMMAND adjointforge_parallel_benchmark --smoke)
            set_tests_properties(parallel_validation PROPERTIES TIMEOUT 90)
            add_test(NAME curve_validation COMMAND adjointforge_acceleration_benchmark --curve 1)
        endif()
    endif()
    add_executable(adjointforge_sparse_benchmark benchmarks/sparse.cpp)
    target_link_libraries(adjointforge_sparse_benchmark PRIVATE AdjointForge::AdjointForge)
    add_executable(adjointforge_custom_benchmark benchmarks/custom.cpp)
    target_link_libraries(adjointforge_custom_benchmark PRIVATE AdjointForge::AdjointForge)
    if(ADJOINTFORGE_BUILD_ACCELERATION)
        target_compile_definitions(adjointforge_custom_benchmark PRIVATE AF_BENCH_ACCELERATION=1)
        target_link_libraries(adjointforge_custom_benchmark PRIVATE AdjointForge::Acceleration)
    endif()
    add_executable(adjointforge_preparation_benchmark benchmarks/preparation.cpp)
    target_link_libraries(adjointforge_preparation_benchmark PRIVATE AdjointForge::AdjointForge)
    add_executable(adjointforge_compact_benchmark benchmarks/compact.cpp)
    target_link_libraries(adjointforge_compact_benchmark PRIVATE AdjointForge::AdjointForge)
    if(ADJOINTFORGE_BUILD_ACCELERATION)
        target_compile_definitions(adjointforge_compact_benchmark PRIVATE AF_BENCH_PARALLEL=1)
        target_link_libraries(adjointforge_compact_benchmark PRIVATE AdjointForge::Acceleration)
    endif()
    add_executable(adjointforge_second_order_benchmark benchmarks/second_order.cpp)
    target_link_libraries(adjointforge_second_order_benchmark PRIVATE AdjointForge::AdjointForge)
    add_executable(adjointforge_benchmark benchmarks/replay.cpp)
    target_link_libraries(adjointforge_benchmark PRIVATE AdjointForge::AdjointForge)
    if(ADJOINTFORGE_BUILD_ACCELERATION)
        add_executable(adjointforge_benchmark_environment benchmarks/environment.cpp)
        target_link_libraries(adjointforge_benchmark_environment PRIVATE AdjointForge::Acceleration)
        target_compile_definitions(adjointforge_benchmark_environment PRIVATE
            AF_COMPILER="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}"
            AF_BUILD_CONFIG="$<CONFIG>")
        # Run serially to keep the benchmarks from competing for CPU time.
        add_custom_target(adjointforge_measure
            COMMAND adjointforge_benchmark_environment
            COMMAND adjointforge_fused_benchmark
            COMMAND adjointforge_vector_math_benchmark
            COMMAND adjointforge_vector_exp_benchmark
            COMMAND adjointforge_tuning_benchmark
            COMMAND adjointforge_jvp_benchmark
            COMMAND adjointforge_hvp_benchmark
            COMMAND adjointforge_dense_benchmark
            COMMAND adjointforge_sparse_benchmark
            COMMAND adjointforge_parallel_sparse_benchmark
            COMMAND adjointforge_preparation_benchmark
            COMMAND adjointforge_compact_benchmark
            COMMAND adjointforge_workers_benchmark
            # A high-water mark persists for the lifetime of a process.
            COMMAND ${CMAKE_COMMAND} -E echo "Process peaks, nodes 131075, fresh processes"
            COMMAND adjointforge_peak_benchmark values 1
            COMMAND adjointforge_peak_benchmark values 4
            COMMAND adjointforge_peak_benchmark reverse 1
            COMMAND adjointforge_peak_benchmark reverse 4
            COMMAND adjointforge_peak_benchmark jvp 1
            COMMAND adjointforge_peak_benchmark jvp 4
            COMMAND adjointforge_peak_benchmark hvp 1
            COMMAND adjointforge_peak_benchmark hvp 4
            COMMAND adjointforge_peak_benchmark ramp 4
            COMMAND adjointforge_peak_benchmark compile 1
            COMMAND adjointforge_peak_benchmark compile 4
            COMMAND ${CMAKE_COMMAND} -E echo "End process peaks"
            COMMAND adjointforge_packed_reverse_benchmark
            COMMAND adjointforge_discount_exposure_benchmark
            COMMAND adjointforge_discount_exposure_benchmark --uneven
            COMMAND adjointforge_aggregation_benchmark
            COMMAND adjointforge_reduction_benchmark
            COMMAND adjointforge_repeated --benchmark --interpret
            COMMAND adjointforge_repeated --benchmark
            COMMAND adjointforge_custom_benchmark
            COMMAND adjointforge_cache_benchmark
            COMMAND adjointforge_jit_compile_benchmark
            ${finance_commands}
            DEPENDS adjointforge_benchmark_environment adjointforge_vector_math_benchmark
                    adjointforge_fused_benchmark adjointforge_vector_exp_benchmark
                    adjointforge_tuning_benchmark adjointforge_jvp_benchmark
                    adjointforge_hvp_benchmark adjointforge_dense_benchmark
                    adjointforge_sparse_benchmark adjointforge_parallel_sparse_benchmark
                    adjointforge_preparation_benchmark adjointforge_compact_benchmark
                    adjointforge_workers_benchmark adjointforge_packed_reverse_benchmark
                    adjointforge_discount_exposure_benchmark
                    adjointforge_peak_benchmark adjointforge_finance_benchmark
                    adjointforge_aggregation_benchmark adjointforge_reduction_benchmark
                    adjointforge_repeated adjointforge_custom_benchmark
                    adjointforge_cache_benchmark adjointforge_jit_compile_benchmark
            USES_TERMINAL VERBATIM)
    endif()
    if(BUILD_TESTING)
        add_test(NAME sparse_validation COMMAND adjointforge_sparse_benchmark --smoke)
        add_test(NAME preparation_validation COMMAND adjointforge_preparation_benchmark --smoke)
        add_test(NAME compact_validation COMMAND adjointforge_compact_benchmark --smoke)
        if(ADJOINTFORGE_BUILD_ACCELERATION)
            add_test(NAME compact_pools_validation COMMAND adjointforge_compact_benchmark --pools --smoke)
        endif()
        add_test(NAME custom_validation COMMAND adjointforge_custom_benchmark --smoke)
        add_test(NAME second_order_validation COMMAND adjointforge_second_order_benchmark --smoke)
        add_test(NAME benchmark_validation COMMAND adjointforge_benchmark 5)
    endif()
endif()

# Only the default header package is independent of the target architecture.
set(CPACK_GENERATOR ZIP)
option(ADJOINTFORGE_RELEASE_PACKAGE "Use the project version without a development suffix" OFF)
set(CPACK_PACKAGE_FILE_NAME "AdjointForge-${PROJECT_VERSION}")
if(NOT ADJOINTFORGE_RELEASE_PACKAGE)
    string(APPEND CPACK_PACKAGE_FILE_NAME "-dev")
    if(ADJOINTFORGE_SOURCE_REVISION)
        string(SUBSTRING "${ADJOINTFORGE_SOURCE_REVISION}" 0 12 short_revision)
        string(APPEND CPACK_PACKAGE_FILE_NAME ".${short_revision}")
    endif()
endif()
if(ADJOINTFORGE_BUILD_ACCELERATION)
    string(APPEND CPACK_PACKAGE_FILE_NAME "-${CMAKE_SYSTEM_NAME}-${target_bits}bit-${CMAKE_CXX_COMPILER_ID}")
    if(adjointforge_has_jit)
        string(APPEND CPACK_PACKAGE_FILE_NAME "-jit")
    endif()
elseif(ADJOINTFORGE_RELEASE_PACKAGE OR ADJOINTFORGE_SOURCE_REVISION)
    string(APPEND CPACK_PACKAGE_FILE_NAME "-headers")
endif()
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "C++17 automatic differentiation")
set(CPACK_PACKAGE_VENDOR "AdjointForge contributors")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
include(CPack)
