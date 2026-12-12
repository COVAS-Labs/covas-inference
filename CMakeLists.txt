cmake_minimum_required(VERSION 3.24)
project(covas_inference VERSION 0.3.3 LANGUAGES C CXX)
if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(COVAS_BUILD_PYTHON "Build nanobind Python extension (_native)" ON)
option(COVAS_BUILD_APP "Build standalone cross-platform covas-inference desktop + server binary" ON)
option(COVAS_STATIC_APP "Statically link llama.cpp/ggml/covas_native into a single standalone executable" OFF)
option(COVAS_BUILD_TESTS "Build native C++ unit tests" ON)
option(COVAS_AUTO_VULKAN "Auto-enable GGML_VULKAN when Vulkan SDK and glslc are available" ON)
option(COVAS_FETCH_SPIRV_HEADERS "Fetch header-only SPIRV-Headers when GGML_VULKAN is enabled and not installed on system" ON)

if(COVAS_AUTO_VULKAN
   AND NOT GGML_VULKAN
   AND NOT GGML_CUDA
   AND NOT GGML_HIP
   AND NOT GGML_METAL
   AND NOT GGML_SYCL
   AND NOT GGML_OPENCL)
    find_package(Vulkan QUIET)
    find_program(COVAS_GLSLC glslc)
    if(Vulkan_FOUND AND COVAS_GLSLC)
        message(STATUS "covas_inference: Vulkan SDK and glslc detected (${COVAS_GLSLC}); enabling GGML_VULKAN=ON")
        set(GGML_VULKAN ON CACHE BOOL "ggml: use Vulkan" FORCE)
    else()
        message(STATUS "covas_inference: Vulkan SDK or glslc not found; keeping CPU backend")
    endif()
endif()

if(GGML_VULKAN)
    find_package(SPIRV-Headers CONFIG QUIET)
    if(NOT SPIRV-Headers_FOUND)
        if(COVAS_FETCH_SPIRV_HEADERS)
            message(STATUS "covas_inference: system SPIRV-Headers not found; fetching header-only KhronosGroup/SPIRV-Headers (vulkan-sdk-1.4.363.0)")
            unset(SPIRV-Headers_DIR CACHE)
            include(FetchContent)
            set(SPIRV_HEADERS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
            set(SPIRV_HEADERS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
            FetchContent_Declare(
                SPIRV-Headers
                GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Headers.git
                GIT_TAG vulkan-sdk-1.4.363.0
                GIT_SHALLOW TRUE
                OVERRIDE_FIND_PACKAGE
            )
        else()
            message(FATAL_ERROR "GGML_VULKAN requires SPIRV-Headers (install spirv-headers or enable COVAS_FETCH_SPIRV_HEADERS)")
        endif()
    endif()
endif()

# Configure portable RPATHs before adding llama.cpp so all bundled shared libraries
# resolve siblings from their installed directory without requiring LD_LIBRARY_PATH.
if(APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
    set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)

# Configure llama.cpp / ggml build options before add_subdirectory
if(COVAS_STATIC_APP AND NOT COVAS_BUILD_PYTHON)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build static libraries for single-binary app" FORCE)
else()
    set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries" FORCE)
endif()
set(GGML_BACKEND_DL OFF CACHE BOOL "Build ggml backends as linked libraries" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "Build llama-common" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "Disable subprocess in llama-common" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Disable upstream llama.cpp tests" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "Disable upstream llama.cpp tools" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Disable upstream llama.cpp examples" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Disable upstream llama-server" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "Disable upstream llama app" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "Disable OpenSSL in upstream llama.cpp" FORCE)

# Ensure required COVAS state-extension patches are applied to third_party/llama.cpp
set(_covas_llama_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
set(_covas_llama_patch "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama.cpp-covas-state-ext.patch")
if(EXISTS "${_covas_llama_dir}/include/llama.h")
    file(READ "${_covas_llama_dir}/include/llama.h" _covas_llama_h)
    string(FIND "${_covas_llama_h}" "LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY" _covas_has_patch)
    if(_covas_has_patch EQUAL -1 AND EXISTS "${_covas_llama_patch}")
        find_package(Git REQUIRED)
        message(STATUS "covas_inference: applying patches/llama.cpp-covas-state-ext.patch to third_party/llama.cpp")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" apply --whitespace=nowarn "${_covas_llama_patch}"
            WORKING_DIRECTORY "${_covas_llama_dir}"
            RESULT_VARIABLE _covas_patch_rc
            ERROR_VARIABLE _covas_patch_err
        )
        if(NOT _covas_patch_rc EQUAL 0)
            message(FATAL_ERROR "Failed to apply ${_covas_llama_patch}: ${_covas_patch_err}")
        endif()
    endif()
endif()

add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)
add_subdirectory(native)
if(COVAS_BUILD_APP)
    add_subdirectory(apps/covas-inference)
endif()

if(COVAS_BUILD_PYTHON)
    set(_covas_lib_dest "covas_inference/_lib")

    install(TARGETS covas_native llama llama-common ggml ggml-base
        LIBRARY DESTINATION "${_covas_lib_dest}" COMPONENT covas_python
        RUNTIME DESTINATION "${_covas_lib_dest}" COMPONENT covas_python
    )

    set(_covas_backend_candidates
        ${GGML_AVAILABLE_BACKENDS}
        ggml-cpu
        ggml-vulkan
        ggml-hip
        ggml-cuda
        ggml-blas
        ggml-metal
        ggml-opencl
        ggml-sycl
        ggml-rpc
    )
    list(REMOVE_DUPLICATES _covas_backend_candidates)

    foreach(_backend_target IN LISTS _covas_backend_candidates)
        if(TARGET "${_backend_target}")
            get_target_property(_target_type "${_backend_target}" TYPE)
            if(_target_type STREQUAL "SHARED_LIBRARY" OR _target_type STREQUAL "MODULE_LIBRARY")
                install(TARGETS "${_backend_target}"
                    LIBRARY DESTINATION "${_covas_lib_dest}" COMPONENT covas_python
                    RUNTIME DESTINATION "${_covas_lib_dest}" COMPONENT covas_python
                )
            endif()
        endif()
    endforeach()
endif()
