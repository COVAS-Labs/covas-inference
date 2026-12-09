#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Syncing environment and rebuilding native extension..."
uv sync --reinstall-package covas-inference "$@"

TEST_BIN="$(find "$ROOT_DIR/build" -maxdepth 4 -type f -name 'covas_native_tests' | head -n 1 || true)"
if [[ -n "$TEST_BIN" ]]; then
    echo "==> Running C++ native tests: $TEST_BIN"
    "$TEST_BIN" "$ROOT_DIR/third_party/llama.cpp/models/ggml-vocab-llama-bpe.gguf"
else
    echo "==> Warning: covas_native_tests binary not found under build/"
fi

echo "==> Running Python test suite..."
uv run pytest -v
