#!/usr/bin/env bash
# One-command dev build: configure + build into build/, then copy the _core extension
# into python/hgsse/ so `import hgsse` works from the source tree (pytest adds python/
# to sys.path).
#
# Environment overrides:
#   PYTHON       interpreter to build against   (default: .venv/bin/python, or the main
#                checkout's .venv when run from a git worktree)
#   BUILD_DIR    build directory                (default: build)
#   BUILD_TYPE   CMake build type               (default: Release)
#   HGSSE_CUDA   AUTO | ON | OFF                (default: AUTO)
#   CUDACXX      path to nvcc                   (default: autodetected under /usr/local/cuda*)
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
VENV_BIN="$(dirname "$PYTHON")"
CMAKE="${CMAKE:-$VENV_BIN/cmake}"
command -v "$CMAKE" >/dev/null 2>&1 || CMAKE=cmake
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
HGSSE_CUDA="${HGSSE_CUDA:-AUTO}"

# nvcc is usually not on PATH; point CMake at it if we can find one.
if [[ "$HGSSE_CUDA" != "OFF" && -z "${CUDACXX:-}" ]] && ! command -v nvcc >/dev/null 2>&1; then
  for d in /usr/local/cuda/bin /usr/local/cuda-12.9/bin; do
    if [[ -x "$d/nvcc" ]]; then export CUDACXX="$d/nvcc"; break; fi
  done
fi

GEN_ARGS=()
if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]] && [[ -x "$VENV_BIN/ninja" ]]; then
  GEN_ARGS=(-G Ninja -DCMAKE_MAKE_PROGRAM="$VENV_BIN/ninja")
fi

"$CMAKE" -S "$ROOT" -B "$BUILD_DIR" "${GEN_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DPython_EXECUTABLE="$PYTHON" \
  -DHGSSE_CUDA="$HGSSE_CUDA"
"$CMAKE" --build "$BUILD_DIR" --parallel

shopt -s nullglob
mods=("$BUILD_DIR"/_core*.so)
if [[ ${#mods[@]} -ne 1 ]]; then
  echo "build.sh: expected exactly one _core*.so in $BUILD_DIR, found ${#mods[@]}" >&2
  exit 1
fi
rm -f "$ROOT"/python/hgsse/_core*.so
cp -f "${mods[0]}" "$ROOT/python/hgsse/"
echo "build.sh: installed $(basename "${mods[0]}") into python/hgsse/"
