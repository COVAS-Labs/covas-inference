# Generates embedded_assets.hpp from index.html and model_profiles.json (pure CMake, no Python!)
# Uses hex byte arrays instead of raw string literals to avoid MSVC's 16,380-byte C2026 limit.

function(covas_embed_file _input_path _var_name _out_var)
    file(READ "${_input_path}" _hex HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _bytes "${_hex}")
    set(_snippet "inline constexpr unsigned char ${_var_name}Bytes[] = {\n${_bytes}0x00\n};\n")
    string(APPEND _snippet "inline const char* const ${_var_name} = reinterpret_cast<const char*>(${_var_name}Bytes);\n\n")
    set(${_out_var} "${_snippet}" PARENT_SCOPE)
endfunction()

covas_embed_file("${HTML_INPUT}" "kEmbeddedIndexHtml" _html_code)
covas_embed_file("${PROFILES_INPUT}" "kEmbeddedModelProfilesJson" _profiles_code)

set(_out "#pragma once\n\nnamespace covas_app {\n\n")
string(APPEND _out "${_html_code}")
string(APPEND _out "${_profiles_code}")
string(APPEND _out "} // namespace covas_app\n")

file(WRITE "${HEADER_OUTPUT}" "${_out}")
