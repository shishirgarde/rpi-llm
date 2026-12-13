#!/usr/bin/env bash
# export-qwen3.sh - .asmbin files of Qwen3-0.6B for the Pi, with upstream
# llm.asm's exporter (on the PC: needs numpy and the upstream checkout that
# `make upstream` fetches).
#
#   scripts/export-qwen3.sh [checkpoint dir] [output dir]
#   defaults: models/Qwen3-0.6B  models
#
# Writes three files:
#   qwen3-0.6b-q8_0.asmbin      Q8_0 everywhere (FP16 scales)        ~ 0.64 GB
#   qwen3-0.6b-q4_k.asmbin      Q4_K layers, Q8_0 embedding / head   ~ 0.42 GB
#   qwen3-0.6b-q4_k-e4.asmbin   Q4_K layers, Q4_0 embedding / head   ~ 0.35 GB
# The LM head (151,936 x 1024, tied to the embedding) is a large share of
# the work per token on a 0.6B model, so the last file is the fastest.

set -eu
cd "$(dirname "$0")/.."
SRC=${1:-models/Qwen3-0.6B}
OUT=${2:-models}
PY=${PY:-.venv/bin/python}
EXPORT=third_party/llm.asm/scripts/export_weights.py
mkdir -p "$OUT"

one() {   # $1 = name, rest = exporter arguments
    local name=$1; shift
    local f=$OUT/qwen3-0.6b-$name.asmbin
    if [ -s "$f" ]; then echo "have $f"; return; fi
    echo "exporting $f"
    "$PY" "$EXPORT" --model-dir "$SRC" --out "$f.part" --max-seq-len 4096 "$@"
    mv "$f.part" "$f"
}

one q8_0    --quant q8_0 --scale-dtype fp16
one q4_k    --quant q4_k
one q4_k-e4 --quant q4_k --embed-quant q4_0
ls -l "$OUT"/qwen3-0.6b-*.asmbin
