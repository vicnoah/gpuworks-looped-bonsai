#!/bin/sh
# llama-server launcher for a *looped* (recurrent-depth) Bonsai GGUF.
#
# The core block range of the ternary Bonsai 2.5 27B GGUF is baked `LOOP_PASSES`
# times into a derived GGUF at container start (llama.cpp's qwen35 arch has no
# num_loops support, so the repetition must live in the file, not in a flag).
# The result is a drop-in model: stock llama-server then executes the core
# blocks T times per token, which is exactly what the looped transformer does.
set -eu

MODEL_ROOT="${GPUWORKS_MODEL_PATH:-/model}"
HOST="${GPUWORKS_API_HOST:-0.0.0.0}"
PORT="${GPUWORKS_API_PORT:-8080}"
SERVED_NAME="${GPUWORKS_SERVED_MODEL_NAME:-looped-bonsai}"

CTX="${BONSAI_CTX:-32768}"
NGL="${BONSAI_NGL:-99}"
PASSES="${LOOP_PASSES:-2}"
LOOP_START="${LOOP_START:-24}"
LOOP_END="${LOOP_END:-40}"
CACHE="${LOOP_CACHE:-/tmp/looped}"
SPECULATIVE="${BONSAI_SPECULATIVE:-1}"
KV_TYPE="${BONSAI_KV_TYPE:-q4_0}"

SRC="$(find "$MODEL_ROOT" -maxdepth 2 -type f -name '*PTQ1_0-mtp.gguf' -print -quit 2>/dev/null || true)"
if [ -z "$SRC" ]; then
  echo "No *PTQ1_0-mtp.gguf found under $MODEL_ROOT" >&2
  exit 1
fi

OUT="$CACHE/$(basename "$SRC" .gguf)-loop${PASSES}.gguf"
if [ ! -s "$OUT" ]; then
  echo "loopify: baking T=$PASSES (core ${LOOP_START}..$((LOOP_END - 1))) from $SRC" >&2
  mkdir -p "$CACHE"
  python3 /opt/loop/tools/loopify_gguf.py "$SRC" "$OUT" \
    --start "$LOOP_START" --end "$LOOP_END" --passes "$PASSES" >&2
fi

set -- \
  -m "$OUT" \
  --host "$HOST" --port "$PORT" \
  --alias "$SERVED_NAME" \
  -ngl "$NGL" -fa on -c "$CTX" -np 1 \
  --jinja --metrics \
  --cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0

# The MTP draft head survives the rewrite (it is the last block, shifted), so
# speculative decoding still works on the looped file.
if [ "$SPECULATIVE" = "1" ]; then
  set -- \
    --spec-type draft-mtp \
    --spec-draft-n-min 0 \
    --spec-draft-n-max 3 \
    --spec-draft-p-min 0.1 \
    "$@"
fi

exec llama-server "$@"
