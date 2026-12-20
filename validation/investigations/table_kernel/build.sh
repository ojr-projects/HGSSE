#!/usr/bin/env bash
# Build the standalone table-kernel prototype against the engine's core library (read-only
# use of src/core headers and build/libhgsse_core.a; run scripts/build.sh first).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
g++ -O3 -march=native -fopenmp -std=c++20 -I"$ROOT/src" \
  "$HERE/table_kernel.cpp" "$ROOT/build/libhgsse_core.a" -o "$HERE/table_kernel"
echo "built $HERE/table_kernel"
