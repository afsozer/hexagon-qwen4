#!/bin/bash
# Build Hexagon v79 HVX+HMX DSP skeleton (build/libqwen4_skel.so) using WSL2 Hexagon SDK 6.7.0.0.
set -euo pipefail
SDK="${HEXAGON_SDK_ROOT:-/opt/hexagon-sdk/6.7.0.0}"
BIN="$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/build"

"$BIN/hexagon-clang" -mv79 -mhvx -mhvx-length=128B -mhvx-ieee-fp -mhmx \
  -O3 -fPIC -ffreestanding -fno-builtin -DQ4_EXPERIMENTAL_HMX \
  -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$ROOT/src" -Wall -Wextra \
  -c "$ROOT/src/qwen4_skel.c" -o "$ROOT/build/qwen4_skel.o"

"$BIN/hexagon-link" -shared -T "$ROOT/src/hexagon_skel.lds" -soname libqwen4_skel.so \
  -o "$ROOT/build/libqwen4_skel.so" "$ROOT/build/qwen4_skel.o"

rm -f "$ROOT/build/qwen4_skel.o"
ls -lh "$ROOT/build/libqwen4_skel.so"
