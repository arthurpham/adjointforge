cmake_minimum_required(VERSION 3.16)
project(AdjointForgeConsumer LANGUAGES CXX)

find_package(AdjointForge 0.1 CONFIG REQUIRED)

add_library(pricing STATIC model.cpp risk.cpp)
target_include_directories(pricing PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(pricing PRIVATE AdjointForge::AdjointForge)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE pricing)
if(DEFINED EXPECTED_BITS)
    target_compile_definitions(consumer PRIVATE EXPECTED_BITS=${EXPECTED_BITS})
endif()

enable_testing()
add_test(NAME consumer COMMAND consumer)

if(TARGET AdjointForge::Acceleration)
    add_executable(accelerated_consumer accelerated.cpp)
    target_link_libraries(accelerated_consumer PRIVATE AdjointForge::Acceleration)
    add_test(NAME accelerated_consumer COMMAND accelerated_consumer)
endif()
