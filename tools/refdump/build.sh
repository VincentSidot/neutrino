#!/usr/bin/env bash
# Build refdump against an existing llama.cpp build (headers from the source
# tree, shared libraries from build/bin). LLAMA_CPP overrides the location.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
llama="${LLAMA_CPP:-$HOME/dev/thirdparty/cpp/llama.cpp}"
bin="$llama/build/bin"
out="$here/build"
cxx="${CXX:-g++}"

for f in "$llama/include/llama.h" "$llama/ggml/include/ggml.h" "$llama/common/build-info.h" \
         "$bin/libllama.so" "$bin/libggml.so" "$bin/libggml-base.so" "$bin/libllama-common.so"; do
    [ -e "$f" ] || { echo "build.sh: missing $f (set LLAMA_CPP)" >&2; exit 1; }
done

mkdir -p "$out"
# -isystem: warnings from llama.cpp's headers are not ours to fix.
"$cxx" -std=c++17 -O2 -g -Wall -Wextra \
    -isystem "$llama/include" -isystem "$llama/ggml/include" -isystem "$llama/common" \
    "$here/refdump.cpp" -o "$out/refdump" \
    -L"$bin" -Wl,-rpath,"$bin" -lllama -lllama-common -lggml -lggml-base

# dequant needs only the gguf parser and the type traits, both in ggml-base.
"$cxx" -std=c++17 -O2 -g -Wall -Wextra \
    -isystem "$llama/ggml/include" \
    "$here/dequant.cpp" -o "$out/dequant" \
    -L"$bin" -Wl,-rpath,"$bin" -lggml-base

echo "built $out/refdump and $out/dequant against $llama"
