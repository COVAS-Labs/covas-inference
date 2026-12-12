option(COVAS_APP_WEBVIEW "Enable native desktop WebView window (webview/webview)" ON)

set(_embed_hdr "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_assets.hpp")
set(_html_src "${CMAKE_CURRENT_SOURCE_DIR}/ui/index.html")
set(_profiles_src "${CMAKE_SOURCE_DIR}/python/covas_inference/data/model_profiles.json")
set(_icon_src "${CMAKE_CURRENT_SOURCE_DIR}/assets/icon.png")

file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(
    OUTPUT "${_embed_hdr}"
    COMMAND ${CMAKE_COMMAND}
        -DHTML_INPUT=${_html_src}
        -DPROFILES_INPUT=${_profiles_src}
        -DICON_INPUT=${_icon_src}
        -DHEADER_OUTPUT=${_embed_hdr}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_assets.cmake"
    DEPENDS "${_html_src}" "${_profiles_src}" "${_icon_src}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_assets.cmake"
    COMMENT "Embedding covas-inference WebUI, model_profiles.json, and icon.png"
)

set(_app_platform_sources "")
if(WIN32)
    list(APPEND _app_platform_sources assets/app.rc)
elseif(APPLE)
    enable_language(OBJCXX)
    list(APPEND _app_platform_sources src/macos_icon.mm)
endif()

add_executable(covas-inference
    src/main.cpp
    src/server.cpp
    src/downloader.cpp
    ${_app_platform_sources}
    "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/vendor/cpp-httplib/httplib.cpp"
    "${_embed_hdr}"
)

target_include_directories(covas-inference
    PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
        "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/vendor"
        "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/vendor/cpp-httplib"
)

target_link_libraries(covas-inference PRIVATE covas::native)

if(WIN32)
    target_compile_definitions(covas-inference PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(covas-inference PRIVATE ws2_32 dwmapi)
elseif(APPLE)
    target_link_libraries(covas-inference PRIVATE "-framework Cocoa")
endif()

# Optional native desktop WebView via webview/webview (WebView2 on Win, WKWebView on macOS, WebKitGTK on Linux)
if(COVAS_APP_WEBVIEW)
    set(_can_webview FALSE)
    if(WIN32 OR APPLE)
        set(_can_webview TRUE)
    elseif(UNIX)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(WEBKITGTK QUIET webkit2gtk-4.1 gtk+-3.0)
            if(NOT WEBKITGTK_FOUND)
                pkg_check_modules(WEBKITGTK QUIET webkit2gtk-4.0 gtk+-3.0)
            endif()
            if(WEBKITGTK_FOUND)
                set(_can_webview TRUE)
            endif()
        endif()
    endif()

    if(_can_webview)
        include(FetchContent)
        set(WEBVIEW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(WEBVIEW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(WEBVIEW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
        set(WEBVIEW_ENABLE_PACKAGING OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            webview
            GIT_REPOSITORY https://github.com/webview/webview.git
            GIT_TAG 0.12.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(webview)
        target_link_libraries(covas-inference PRIVATE webview::core_static)
        target_compile_definitions(covas-inference PRIVATE COVAS_APP_HAS_WEBVIEW=1)
        if(UNIX AND NOT APPLE AND WEBKITGTK_FOUND)
            target_include_directories(covas-inference PRIVATE ${WEBKITGTK_INCLUDE_DIRS})
            target_link_libraries(covas-inference PRIVATE ${WEBKITGTK_LIBRARIES})
        endif()
        message(STATUS "covas-inference: native desktop WebView enabled (webview/webview 0.12.0)")
    else()
        message(STATUS "covas-inference: WebKitGTK dev headers not found; building server + browser UI mode")
    endif()
endif()

if(APPLE)
    set_target_properties(covas-inference PROPERTIES
        BUILD_RPATH "@executable_path;@loader_path"
        INSTALL_RPATH "@executable_path;@loader_path"
    )
elseif(UNIX)
    set_target_properties(covas-inference PROPERTIES
        BUILD_RPATH_USE_ORIGIN ON
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()

install(TARGETS covas-inference RUNTIME DESTINATION bin COMPONENT covas_app)
