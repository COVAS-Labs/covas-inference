# Generate byte arrays for the native model catalog or standalone desktop assets.
# Uses hex byte arrays instead of raw string literals to avoid MSVC's 16,380-byte C2026 limit.

function(covas_embed_file _input_path _var_name _out_var)
    file(READ "${_input_path}" _hex HEX)
    string(LENGTH "${_hex}" _hex_len)
    math(EXPR _byte_len "${_hex_len} / 2")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _bytes "${_hex}")
    set(_snippet "inline constexpr unsigned char ${_var_name}Bytes[] = {\n${_bytes}0x00\n};\n")
    string(APPEND _snippet "inline constexpr std::size_t ${_var_name}Size = ${_byte_len};\n")
    string(APPEND _snippet "inline const char* const ${_var_name} = reinterpret_cast<const char*>(${_var_name}Bytes);\n\n")
    set(${_out_var} "${_snippet}" PARENT_SCOPE)
endfunction()

set(_out "#pragma once\n#include <cstddef>\n\n")
if(DEFINED PROFILES_INPUT)
    covas_embed_file("${PROFILES_INPUT}" "kEmbeddedModelProfilesJson" _profiles_code)
    string(APPEND _out "namespace covas {\n${_profiles_code}}\n")
else()
    covas_embed_file("${HTML_INPUT}" "kEmbeddedIndexHtml" _html_code)
    covas_embed_file("${ICON_INPUT}" "kEmbeddedIconPng" _icon_code)
    string(APPEND _out "namespace covas_app {\n${_html_code}${_icon_code}}\n")
endif()
file(WRITE "${HEADER_OUTPUT}" "${_out}")
