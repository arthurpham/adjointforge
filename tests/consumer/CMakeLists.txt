cmake_minimum_required(VERSION 3.16)
project(AdjointForgeConsumer LANGUAGES CXX)

find_package(AdjointForge 0.1 CONFIG REQUIRED)
add_executable(consumer main.cpp model.cpp)
target_link_libraries(consumer PRIVATE AdjointForge::AdjointForge)
if(DEFINED EXPECTED_BITS)
    target_compile_definitions(consumer PRIVATE EXPECTED_BITS=${EXPECTED_BITS})
endif()

enable_testing()
add_test(NAME consumer COMMAND consumer)
