cmake_minimum_required(VERSION 3.16)

# Give each probe a fresh scope, as find_package does when selecting a
# candidate. Exercise only this installation, regardless of other prefixes.
function(check_version requested compatible exact)
    set(PACKAGE_FIND_VERSION "${requested}")
    string(REPLACE "." ";" parts "${requested}")
    list(GET parts 0 PACKAGE_FIND_VERSION_MAJOR)
    list(GET parts 1 PACKAGE_FIND_VERSION_MINOR)
    list(GET parts 2 PACKAGE_FIND_VERSION_PATCH)
    set(PACKAGE_FIND_VERSION_COUNT 3)
    include("${VERSION_FILE}")
    if(NOT PACKAGE_VERSION STREQUAL INSTALLED_VERSION OR
       (compatible AND NOT PACKAGE_VERSION_COMPATIBLE) OR
       (NOT compatible AND PACKAGE_VERSION_COMPATIBLE) OR
       (exact AND NOT PACKAGE_VERSION_EXACT) OR
       (NOT exact AND PACKAGE_VERSION_EXACT))
        message(FATAL_ERROR "Unexpected version selection for ${requested} against ${INSTALLED_VERSION}")
    endif()
endfunction()

string(REPLACE "." ";" fields "${INSTALLED_VERSION}")
list(GET fields 0 major)
list(GET fields 1 minor)
list(GET fields 2 patch)
check_version("${INSTALLED_VERSION}" TRUE TRUE)
math(EXPR next_patch "${patch} + 1")
check_version("${major}.${minor}.${next_patch}" FALSE FALSE)
if(patch GREATER 0)
    check_version("${major}.${minor}.0" TRUE FALSE)
endif()
if(minor GREATER 0)
    math(EXPR previous_minor "${minor} - 1")
    check_version("${major}.${previous_minor}.0" FALSE FALSE)
endif()
math(EXPR next_minor "${minor} + 1")
check_version("${major}.${next_minor}.0" FALSE FALSE)
