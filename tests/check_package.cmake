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
