#!/usr/bin/env bash
# Build the extension, then run the test suite. Extra arguments go to pytest,
# e.g. scripts/test.sh -k bitmatrix   or   scripts/test.sh -m "not slow".
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"

"$ROOT/scripts/build.sh"
cd "$ROOT"
exec "$PYTHON" -m pytest "$@"
