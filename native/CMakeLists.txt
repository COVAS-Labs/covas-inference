set(_catalog_src "${CMAKE_SOURCE_DIR}/python/covas_inference/data/model_profiles.json")
set(_catalog_hdr "${CMAKE_CURRENT_BINARY_DIR}/generated/model_catalog.hpp")
add_custom_command(
    OUTPUT "${_catalog_hdr}"
    COMMAND ${CMAKE_COMMAND} -DPROFILES_INPUT=${_catalog_src} -DHEADER_OUTPUT=${_catalog_hdr}
            -P "${CMAKE_SOURCE_DIR}/cmake/embed_assets.cmake"
    DEPENDS "${_catalog_src}" "${CMAKE_SOURCE_DIR}/cmake/embed_assets.cmake"
    COMMENT "Embedding the native model catalog"
    VERBATIM
)

add_library(covas_native
    "${_catalog_hdr}"
    src/backend.cpp
    src/model.cpp
    src/context.cpp
    src/sampler.cpp
    src/chat.cpp
    src/sha256.cpp
    src/prompt.cpp
    src/kv_sizing.cpp
    src/kv_rerope.cpp
    src/kv_hybrid_rerope.cpp
    src/kv_prefix.cpp
    src/metrics.cpp
    src/engine.cpp
    src/covas_c.cpp
)
add_library(covas::native ALIAS covas_native)

target_include_directories(covas_native
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/generated
        ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/src
        ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/vendor
)

target_link_libraries(covas_native
    PUBLIC
        llama
    PRIVATE
        llama-common
)

target_compile_features(covas_native PUBLIC cxx_std_20)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(covas_native PRIVATE COVAS_BUILDING_SHARED)
else()
    target_compile_definitions(covas_native PUBLIC COVAS_STATIC)
endif()

set_target_properties(covas_native PROPERTIES
    CXX_VISIBILITY_PRESET hidden
)

if(APPLE)
    set_target_properties(covas_native PROPERTIES
        BUILD_RPATH "@loader_path"
        INSTALL_RPATH "@loader_path"
    )
elseif(UNIX)
    set_target_properties(covas_native PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()

if(COVAS_BUILD_PYTHON)
    find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_DIR
        RESULT_VARIABLE _nb_rc
    )
    if(NOT _nb_rc EQUAL 0)
        message(FATAL_ERROR "Failed to locate nanobind cmake directory via ${Python_EXECUTABLE}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${nanobind_DIR}")
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_native NB_STATIC bindings/module.cpp bindings/cache.cpp)
    target_link_libraries(_native PRIVATE covas_native)

    if(APPLE)
        set_target_properties(_native PROPERTIES INSTALL_RPATH "@loader_path/_lib")
    elseif(UNIX)
        set_target_properties(_native PROPERTIES INSTALL_RPATH "$ORIGIN/_lib")
    endif()

    install(TARGETS _native
        LIBRARY DESTINATION covas_inference COMPONENT covas_python
    )
endif()

if(COVAS_BUILD_TESTS)
    add_executable(covas_native_tests tests/test_native_core.cpp)
    target_link_libraries(covas_native_tests PRIVATE covas_native)
    if(APPLE)
        set_target_properties(covas_native_tests PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
    elseif(UNIX)
        set_target_properties(covas_native_tests PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
    endif()
endif()
