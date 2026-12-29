cmake_minimum_required(VERSION 3.16)
project(AdjointForgeConsumer LANGUAGES CXX)

set(required_components)
if(EXPECT_ACCELERATION)
    list(APPEND required_components Acceleration)
endif()
if(EXPECT_JIT)
    list(APPEND required_components JIT)
endif()
find_package(AdjointForge 0.1 CONFIG REQUIRED COMPONENTS ${required_components})

if(DEFINED EXPECT_ACCELERATION)
    if(EXPECT_ACCELERATION AND NOT TARGET AdjointForge::Acceleration)
        message(FATAL_ERROR "Missing installed acceleration target")
    elseif(NOT EXPECT_ACCELERATION AND (TARGET AdjointForge::Acceleration OR AdjointForge_Acceleration_FOUND))
        message(FATAL_ERROR "Unexpected installed acceleration target")
    endif()
endif()
if(DEFINED EXPECT_JIT AND NOT EXPECT_JIT AND AdjointForge_JIT_FOUND)
    message(FATAL_ERROR "Unexpected native compiler component")
endif()

if(DEFINED EXPECTED_REVISION AND NOT AdjointForge_SOURCE_REVISION STREQUAL EXPECTED_REVISION)
    message(FATAL_ERROR "Installed revision differs from the checked-out source")
endif()
if(EXPECT_ACCELERATION)
    math(EXPR target_bits "8 * ${CMAKE_SIZEOF_VOID_P}")
    if(NOT AdjointForge_TARGET_BITS EQUAL target_bits OR
       NOT AdjointForge_TARGET_SYSTEM STREQUAL CMAKE_SYSTEM_NAME)
        message(FATAL_ERROR "Incorrect installed binary metadata")
    endif()
    if(EXPECT_JIT AND NOT "SSE2" IN_LIST AdjointForge_SIMD_BACKENDS)
        message(FATAL_ERROR "Missing baseline SIMD kernel in native package metadata")
    endif()
    if(DEFINED EXPECTED_BITS AND EXPECT_JIT)
        if((EXPECTED_BITS EQUAL 32 AND NOT AdjointForge_TARGET_ARCHITECTURE STREQUAL "x86") OR
           (EXPECTED_BITS EQUAL 64 AND NOT AdjointForge_TARGET_ARCHITECTURE STREQUAL "x64"))
            message(FATAL_ERROR "Incorrect x86 target in installed package")
        endif()
    endif()
elseif(DEFINED EXPECT_ACCELERATION AND
       (AdjointForge_TARGET_BITS OR AdjointForge_TARGET_ARCHITECTURE OR
        AdjointForge_TARGET_SYSTEM OR AdjointForge_SIMD_BACKENDS))
    message(FATAL_ERROR "Header-only package should be independent of the target")
endif()

add_library(pricing STATIC model.cpp risk.cpp)
target_include_directories(pricing PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(pricing PRIVATE AdjointForge::AdjointForge)
if(MSVC)
    # A public header must compile for hosts that reject size_t truncation.
    target_compile_options(pricing PRIVATE /we4267)
endif()

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE pricing)
if(DEFINED EXPECTED_BITS)
    target_compile_definitions(consumer PRIVATE EXPECTED_BITS=${EXPECTED_BITS})
endif()

enable_testing()
add_test(NAME consumer COMMAND consumer)

# Compile each public header as the first and only include in a translation
# unit. Keep this explicit list so a missing installation fails the build.
set(header_checks)
foreach(header IN ITEMS acceleration adjointforge batch buffer cache checkpoint compact
        custom function hvp jvp operations optimize parallel reduction registry scalar second_order serialization sparse tuning)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/check_${header}.cpp")
    file(GENERATE OUTPUT "${source}" CONTENT "#include <adjointforge/${header}.hpp>\n")
    list(APPEND header_checks "${source}")
endforeach()
add_library(public_headers OBJECT ${header_checks})
target_link_libraries(public_headers PRIVATE AdjointForge::AdjointForge)

add_executable(api_contract api_contract.cpp)
target_link_libraries(api_contract PRIVATE AdjointForge::AdjointForge)
set_target_properties(public_headers api_contract PROPERTIES CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF UNITY_BUILD OFF)
add_test(NAME api_contract COMMAND api_contract)
add_test(NAME package_version COMMAND "${CMAKE_COMMAND}"
    "-DVERSION_FILE=${AdjointForge_DIR}/AdjointForgeConfigVersion.cmake"
    "-DINSTALLED_VERSION=${AdjointForge_VERSION}" -P "${CMAKE_CURRENT_SOURCE_DIR}/version.cmake")

if(TARGET AdjointForge::Acceleration)
    target_compile_definitions(api_contract PRIVATE EXPECT_ACCELERATION=1)
    target_link_libraries(api_contract PRIVATE AdjointForge::Acceleration)
    add_executable(accelerated_consumer accelerated.cpp)
    target_link_libraries(accelerated_consumer PRIVATE AdjointForge::Acceleration)
    if(DEFINED EXPECT_JIT)
        target_compile_definitions(accelerated_consumer PRIVATE EXPECT_JIT=$<BOOL:${EXPECT_JIT}>)
    endif()
    add_test(NAME accelerated_consumer COMMAND accelerated_consumer)
endif()

add_subdirectory(shared)
