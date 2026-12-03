#!/bin/sh
# llama-server launcher for a *looped* Bonsai with the loopedqwen gated-workspace adapter.
#
# At start the base GGUF is rewritten into a looped GGUF:
#   * the core blocks [LOOP_CORE_START, LOOP_CORE_END) are physically repeated
#     T-1 times, so every pass owns its own KV cache and GDN recurrent state;
#   * the 62.8M-parameter adapter (WorkspaceEntry + CrossPassMixer + rank-16
#     LoRA) is pre-folded for this T and appended to the same file.
# The patched llama-server then applies the adapter inside the repeated passes.
set -eu

MODEL_ROOT="${GPUWORKS_MODEL_PATH:-/model}"
HOST="${GPUWORKS_API_HOST:-0.0.0.0}"
PORT="${GPUWORKS_API_PORT:-8080}"
SERVED_NAME="${GPUWORKS_SERVED_MODEL_NAME:-looped-bonsai}"

CTX="${BONSAI_CTX:-32768}"
NGL="${BONSAI_NGL:-99}"
PASSES="${LOOP_PASSES:-3}"
LOOP_START="${LOOP_CORE_START:-24}"
LOOP_END="${LOOP_CORE_END:-40}"
CACHE="${LOOP_CACHE:-/tmp/looped}"
CKPT="${LOOP_ADAPTER:-/opt/loop/ckpt.safetensors}"
SPECULATIVE="${BONSAI_SPECULATIVE:-1}"
KV_TYPE="${BONSAI_KV_TYPE:-q4_0}"

export LOOP_PASSES="$PASSES"
export LOOP_CORE_START="$LOOP_START"
export LOOP_CORE_END="$LOOP_END"
export LOOP_CODA_LAYERS="${LOOP_CODA_LAYERS:-12}"
export LOOP_CD_OMEGA="${LOOP_CD_OMEGA:-0.15}"

SRC="$(find "$MODEL_ROOT" -maxdepth 2 -type f -name '*PTQ1_0-mtp.gguf' -print -quit 2>/dev/null || true)"
if [ -z "$SRC" ]; then
  echo "No *PTQ1_0-mtp.gguf found under $MODEL_ROOT" >&2
  exit 1
fi

SUFFIX="-loop${PASSES}"
if [ -f "$CKPT" ]; then
  # the baked file now also carries the adapter, so it must not reuse a plain-loop cache
  SUFFIX="${SUFFIX}-ws"
fi
OUT="$CACHE/$(basename "$SRC" .gguf)${SUFFIX}.gguf"
if [ ! -s "$OUT" ]; then
  echo "baking: T=$PASSES, core ${LOOP_START}..$((LOOP_END - 1)), adapter=$CKPT" >&2
  mkdir -p "$CACHE"
  set -- --start "$LOOP_START" --end "$LOOP_END" --passes "$PASSES"
  if [ -f "$CKPT" ]; then
    set -- "$@" --adapter "$CKPT" --coda-layers "${LOOP_CODA_LAYERS:-12}"
  fi
  python3 /opt/loop/tools/loopify_gguf.py "$SRC" "$OUT" "$@" >&2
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
