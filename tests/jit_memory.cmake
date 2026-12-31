# Include from the top-level BUILD_TESTING and acceleration block.
if(ADJOINTFORGE_ENABLE_JIT)
    adjointforge_add_test(hvp_layout tests/hvp_layout.cpp)
    target_include_directories(hvp_layout PRIVATE src)
    target_link_libraries(hvp_layout PRIVATE AdjointForge::Acceleration)
    adjointforge_add_test(hvp_pressure tests/hvp_pressure.cpp)
    target_link_libraries(hvp_pressure PRIVATE AdjointForge::Acceleration)

    adjointforge_add_test(hvp_unary tests/hvp_unary.cpp)
    target_link_libraries(hvp_unary PRIVATE AdjointForge::Acceleration)

    adjointforge_add_test(pullback_jit tests/pullback_jit.cpp)
    target_link_libraries(pullback_jit PRIVATE AdjointForge::Acceleration)

    adjointforge_add_test(register_pressure tests/register_pressure.cpp)
    target_link_libraries(register_pressure PRIVATE AdjointForge::Acceleration)

    adjointforge_add_test(jit_generation tests/jit_generation.cpp)
    target_include_directories(jit_generation PRIVATE src)
    target_link_libraries(jit_generation PRIVATE AdjointForge::Acceleration)

    adjointforge_add_test(jit_exponentials tests/jit_exponentials.cpp)
    target_include_directories(jit_exponentials PRIVATE src)
    target_link_libraries(jit_exponentials PRIVATE AdjointForge::Acceleration)

    adjointforge_add_test(jit_layout tests/jit_layout.cpp)
    target_include_directories(jit_layout PRIVATE src)
    target_link_libraries(jit_layout PRIVATE AdjointForge::Acceleration)

    add_executable(jit_permissions tests/jit_permissions.cpp)
    target_include_directories(jit_permissions PRIVATE src)
    target_link_libraries(jit_permissions PRIVATE AdjointForge::Acceleration)
    add_test(NAME jit_permissions COMMAND jit_permissions)
    if(NOT ADJOINTFORGE_REQUIRE_JIT_TEST)
        set_tests_properties(jit_permissions jit_layout jit_generation jit_exponentials register_pressure pullback_jit hvp_layout hvp_pressure hvp_unary PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    if(ADJOINTFORGE_ENABLE_SIMD AND ADJOINTFORGE_CAN_BUILD_SSE2)
        # Reuse the per-source ISA option from cmake/Acceleration.cmake.
        # Keep the mock isolated from the real allocator and installed target.
        add_executable(jit_denied tests/jit_denied.cpp src/cache.cpp src/acceleration.cpp src/hvp.cpp src/jvp.cpp
                       src/cpu.cpp src/native.cpp src/sse2.cpp)
        set_target_properties(jit_denied PROPERTIES UNITY_BUILD OFF INTERPROCEDURAL_OPTIMIZATION OFF)
        target_include_directories(jit_denied PRIVATE src)
        target_compile_definitions(jit_denied PRIVATE AF_ENABLE_JIT=1 AF_HAVE_SSE2=1)
        target_link_libraries(jit_denied PRIVATE AdjointForge::AdjointForge Threads::Threads)
        add_test(NAME jit_denied COMMAND jit_denied)
        set_tests_properties(jit_denied PROPERTIES TIMEOUT 90)
        if(NOT ADJOINTFORGE_REQUIRE_JIT_TEST)
            set_tests_properties(jit_denied PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endif()
endif()
