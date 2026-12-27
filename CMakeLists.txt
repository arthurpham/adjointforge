cmake_minimum_required(VERSION 3.16)
project(AdjointForge VERSION 0.1.0 LANGUAGES CXX)

add_library(adjointforge INTERFACE)
add_library(AdjointForge::AdjointForge ALIAS adjointforge)
set_target_properties(adjointforge PROPERTIES EXPORT_NAME AdjointForge)
target_compile_features(adjointforge INTERFACE cxx_std_17)
target_include_directories(adjointforge INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")

# Embedding the source adds only the library and its alias.
if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    return()
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/AdjointForge")

install(TARGETS adjointforge EXPORT AdjointForgeTargets
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(DIRECTORY include/adjointforge DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/AdjointForge")
install(EXPORT AdjointForgeTargets NAMESPACE AdjointForge:: DESTINATION "${package_dir}")

configure_package_config_file(cmake/AdjointForgeConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/AdjointForgeConfig.cmake"
    INSTALL_DESTINATION "${package_dir}")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/AdjointForgeConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/AdjointForgeConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/AdjointForgeConfigVersion.cmake"
    DESTINATION "${package_dir}")

include(CTest)
if(BUILD_TESTING)
    find_package(Threads REQUIRED)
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
    adjointforge_add_test(passive tests/passive.cpp)
    adjointforge_add_test(jacobian tests/jacobian.cpp)
    adjointforge_add_test(jvp tests/jvp.cpp)
    adjointforge_add_test(storage tests/storage.cpp)
    if(WIN32)
        adjointforge_add_test(windows_headers tests/windows_headers.cpp)
    endif()
endif()

option(ADJOINTFORGE_BUILD_EXAMPLES "Build the option pricing example" OFF)
if(ADJOINTFORGE_BUILD_EXAMPLES)
    add_executable(adjointforge_options examples/black_scholes.cpp)
    target_link_libraries(adjointforge_options PRIVATE AdjointForge::AdjointForge)
endif()

option(ADJOINTFORGE_BUILD_BENCHMARKS "Build the discounted cash flow benchmark" OFF)
if(ADJOINTFORGE_BUILD_BENCHMARKS)
    add_executable(adjointforge_benchmark benchmarks/replay.cpp)
    target_link_libraries(adjointforge_benchmark PRIVATE AdjointForge::AdjointForge)
    if(BUILD_TESTING)
        add_test(NAME benchmark_validation COMMAND adjointforge_benchmark 5)
    endif()
endif()

# A relocatable, architecture-independent development snapshot. The user
# compiling the headers chooses the platform, compiler and C++ runtime.
set(CPACK_GENERATOR ZIP)
set(CPACK_PACKAGE_FILE_NAME "AdjointForge-${PROJECT_VERSION}-dev")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "C++17 automatic differentiation")
set(CPACK_PACKAGE_VENDOR "AdjointForge contributors")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
include(CPack)
