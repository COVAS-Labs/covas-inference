# Generates embedded_assets.hpp from index.html and model_profiles.json (pure CMake, no Python!)
file(READ "${HTML_INPUT}" _html_content)
file(READ "${PROFILES_INPUT}" _profiles_content)

set(_out "#pragma once\n\nnamespace covas_app {\n\n")
string(APPEND _out "inline constexpr const char* kEmbeddedIndexHtml = R\"COVAS_ASSET(\n")
string(APPEND _out "${_html_content}")
string(APPEND _out "\n)COVAS_ASSET\";\n\n")
string(APPEND _out "inline constexpr const char* kEmbeddedModelProfilesJson = R\"COVAS_ASSET(\n")
string(APPEND _out "${_profiles_content}")
string(APPEND _out "\n)COVAS_ASSET\";\n\n")
string(APPEND _out "} // namespace covas_app\n")

file(WRITE "${HEADER_OUTPUT}" "${_out}")
