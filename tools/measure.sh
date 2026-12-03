#!/bin/bash
# Measure a looped-bonsai deployment on one GPU: peak memory, first-token latency,
# decode throughput. Runs the image detached, polls /health, then chats.
#
#   ./measure.sh <image> <ctx> [kv] [spec] [port]
#
# Env overrides:
#   GPU=1              which card to pin (CUDA_VISIBLE_DEVICES)
#   MODEL_DIR=/home/vector/base            contains *PTQ1_0-mtp.gguf
#   CACHE_DIR=/home/vector/loopcache3      contains the pre-baked *-loop<T>-ws.gguf
#   LOOP_PASSES=3
set -u

IMG="${1:?image}"
CTX="${2:-32768}"
KV="${3:-q4_0}"
SPEC="${4:-1}"
PORT="${5:-18080}"
GPU="${GPU:-1}"
PASSES="${LOOP_PASSES:-3}"
MODEL_DIR="${MODEL_DIR:-/home/vector/base}"
CACHE_DIR="${CACHE_DIR:-/home/vector/loopcache3}"
NAME="loop-measure-$PORT"

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1; }
trap cleanup EXIT

cleanup
GPU_BEFORE=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')

docker run -d --name "$NAME" --gpus all \
  -e CUDA_VISIBLE_DEVICES="$GPU" \
  -e GPUWORKS_API_PORT=8080 \
  -e LOOP_PASSES="$PASSES" \
  -e BONSAI_CTX="$CTX" \
  -e BONSAI_KV_TYPE="$KV" \
  -e BONSAI_SPECULATIVE="$SPEC" \
  -e LOOP_CACHE=/cache \
  -v "$MODEL_DIR":/model:ro \
  -v "$CACHE_DIR":/cache \
  -p "$PORT":8080 \
  "$IMG" >/dev/null || { echo "docker run failed"; exit 1; }

T0=$(date +%s)
for _ in $(seq 1 120); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  [ "$code" = "200" ] && break
  if ! docker ps --format '{{.Names}}' | grep -q "^$NAME$"; then
    echo "container exited:"; docker logs "$NAME" 2>&1 | tail -25; exit 1
  fi
  sleep 2
done
BOOT=$(( $(date +%s) - T0 ))
[ "${code:-}" = "200" ] || { echo "health never came up"; docker logs "$NAME" 2>&1 | tail -30; exit 1; }

GPU_AFTER=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
USED=$(( GPU_AFTER - GPU_BEFORE ))

REQ='{"model":"looped-bonsai","messages":[{"role":"user","content":"In one paragraph, explain why the sky is blue. Then list three colours of autumn leaves."}],"max_tokens":160,"temperature":0,"stream":false}'
W0=$(date +%s%N)
RESP=$(curl -s -m 600 -H 'Content-Type: application/json' -d "$REQ" "http://127.0.0.1:$PORT/v1/chat/completions")
WALL=$(python3 -c "print('%.1f' % (($(date +%s%N)-$W0)/1e9))")
TOK=$(printf '%s' "$RESP" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["usage"]["completion_tokens"])' 2>/dev/null || echo 0)
LAT=$(printf '%s' "$RESP" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(int(d.get("timings",{}).get("predicted_ms",0)))' 2>/dev/null || echo 0)
TXT=$(printf '%s' "$RESP" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"][:200].replace(chr(10)," "))' 2>/dev/null || echo "<no answer>")

if [ "$TOK" != "0" ] && [ "$LAT" != "0" ]; then
  TPS=$(python3 -c "print('%.1f' % ($TOK / ($LAT/1000.0)))")
else
  TPS=$(python3 -c "print('%.1f (wall)' % ($TOK / $WALL))" 2>/dev/null || echo "-")
fi

echo "image=$IMG ctx=$CTX kv=$KV spec=$SPEC gpu=$GPU passes=$PASSES"
echo "boot=${BOOT}s  mem=${USED} MiB  tokens=$TOK  wall=${WALL}s  decode=${TPS} tok/s"
echo "answer: $TXT"
