#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BYTECODE_DIR="$(mktemp -d)"
trap 'rm -rf -- "$BYTECODE_DIR"' EXIT

cd "$PROJECT_DIR"

if rg -n --hidden \
  --glob '!tests/test_release_tree.py' \
  --glob '!scripts/check_release.sh' \
  '(/data[0-9]+/|/datanfs[0-9]*/|/home/[^[:space:]]+|sk-[A-Za-z0-9_-]{10,}|hf_[A-Za-z0-9]{10,})' \
  followtable_eval tests envs scripts pyproject.toml README.md THIRD_PARTY_NOTICES.md; then
  echo "Release scan failed: private path or credential-like token found." >&2
  exit 1
fi

PYTHONPYCACHEPREFIX="$BYTECODE_DIR" "$PYTHON_BIN" -m compileall -q followtable_eval tests
PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" -m pytest -p no:cacheprovider
