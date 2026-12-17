#!/usr/bin/env bash
# Build the extension, then run the test suite. Extra arguments go to pytest,
# e.g. scripts/test.sh -k bitmatrix   or   scripts/test.sh -m "not slow".
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Default interpreter: $ROOT/.venv, else the .venv of the main checkout when ROOT is a git
# worktree (worktrees share the main checkout's virtualenv). PYTHON overrides both.
if [[ -z "${PYTHON:-}" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
  if [[ ! -x "$PYTHON" ]]; then
    _common="$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    if [[ -n "$_common" && -x "$(dirname "$_common")/.venv/bin/python" ]]; then
      PYTHON="$(dirname "$_common")/.venv/bin/python"
    fi
  fi
fi
export PYTHON

"$ROOT/scripts/build.sh"
cd "$ROOT"
exec "$PYTHON" -m pytest "$@"
