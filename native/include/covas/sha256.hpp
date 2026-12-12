#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "covas/types.hpp"

namespace covas {

/// Compute lowercase 64-char hex SHA-256 digest of arbitrary bytes.
COVAS_API std::string sha256_hex(const void* data, size_t len);
COVAS_API std::string sha256_hex(std::string_view data);

/// Canonical message hash matching Python `hash_message(role, content)`.
COVAS_API std::string hash_message(std::string_view role, std::string_view content);

/// Canonical chunk token hash matching Python `_hash_chunk_tokens(role, tokens)`.
COVAS_API std::string hash_chunk_tokens(std::string_view role, const std::vector<int32_t>& tokens);

/// Canonical prefix token hash matching Python `_hash_tokens(tokens)`.
COVAS_API std::string hash_tokens(const std::vector<int32_t>& tokens);

} // namespace covas
