cmake_minimum_required(VERSION 3.20)
# Run from a fresh build directory after producing the ZIP with CPack.
file(GLOB packages "${CMAKE_CURRENT_BINARY_DIR}/AdjointForge-*.zip")
list(LENGTH packages count)
if(NOT count EQUAL 1)
    message(FATAL_ERROR "Expected one AdjointForge ZIP in the build directory")
endif()
get_filename_component(folder "${packages}" NAME_WLE)
set(unpacked "${CMAKE_CURRENT_BINARY_DIR}/unpacked package")
file(ARCHIVE_EXTRACT INPUT "${packages}" DESTINATION "${unpacked}")
file(RENAME "${unpacked}/${folder}" "${CMAKE_CURRENT_BINARY_DIR}/installed")
foreach(path IN ITEMS
        include/adjointforge/adjointforge.hpp
        include/adjointforge/acceleration.hpp
        include/adjointforge/jvp.hpp
        include/adjointforge/checkpoint.hpp
        include/adjointforge/sparse.hpp
        include/adjointforge/tuning.hpp
        include/adjointforge/parallel.hpp
        include/adjointforge/buffer.hpp
        include/adjointforge/batch.hpp
        include/adjointforge/optimize.hpp
        share/licenses/AdjointForge/LICENSE)
    if(NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/installed/${path}")
        message(FATAL_ERROR "Missing packaged file ${path}")
    endif()
endforeach()

# Verify the relocated archive independently of its import target.
if(DEFINED EXPECTED_REVISION)
    set(root "${CMAKE_CURRENT_BINARY_DIR}/installed")
    set(info "${root}/share/AdjointForge/build-Release.txt")
    file(STRINGS "${info}" fields)
    if(NOT "revision=${EXPECTED_REVISION}" IN_LIST fields OR
       NOT "configuration=Release" IN_LIST fields OR NOT "jit=ON" IN_LIST fields)
        message(FATAL_ERROR "Incorrect build metadata in ${info}")
    endif()
    file(GLOB_RECURSE archives "${root}/*adjointforge_acceleration.lib" "${root}/*adjointforge_acceleration.a")
    list(LENGTH archives archive_count)
    if(NOT archive_count EQUAL 1)
        message(FATAL_ERROR "Expected one installed static library")
    endif()
    list(GET archives 0 archive)
    get_filename_component(name "${archive}" NAME)
    file(SHA256 "${archive}" digest)
    if(NOT "archive=${name}" IN_LIST fields OR NOT "sha256=${digest}" IN_LIST fields)
        message(FATAL_ERROR "Installed archive and build metadata disagree")
    endif()
    message(STATUS "Verified ${name} SHA256 ${digest}")
endif()
