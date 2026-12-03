#!/bin/bash
# Sweep context length / model variant on one GPU: load, health, one chat, report
# memory + decode throughput. Everything is bind-mounted; no image needed.
#
#   ./sweep.sh <gguf-in-cache> <ctx> [passes] [kv] [spec]
set -u
GGUF="${1:?gguf}"
CTX="${2:-32768}"
PASSES="${3:-3}"
KV="${4:-q4_0}"
SPEC="${5:-1}"
GPU="${6:-1}"
PORT="${PORT:-18080}"
NAME="sweep-$PORT"

docker rm -f "$NAME" >/dev/null 2>&1
BEFORE=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
SPEC_ARGS=""
[ "$SPEC" = "1" ] && SPEC_ARGS="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1"

docker run -d --name "$NAME" --gpus all -e CUDA_VISIBLE_DEVICES="$GPU" -e LOOP_PASSES="$PASSES" -p "$PORT":8080 \
  -v /home/vector/loopbuild2/img/bin:/b:ro -v /home/vector/loopcache3:/cache:ro \
  nvidia/cuda:12.8.1-runtime-ubuntu22.04 bash -lc \
  "LD_LIBRARY_PATH=/b exec /b/llama-server -m /cache/$(basename "$GGUF") \
     -ngl 99 -fa on -c $CTX -np 1 --alias m --host 0.0.0.0 --port 8080 --jinja \
     --cache-type-k $KV --cache-type-v $KV --temp 0.6 $SPEC_ARGS" >/dev/null

ok=0
for _ in $(seq 1 120); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && { ok=1; break; }
  docker ps --format '{{.Names}}' | grep -q "^$NAME$" || break
  sleep 2
done
if [ "$ok" != 1 ]; then
  echo "FAIL  $(basename "$GGUF") ctx=$CTX kv=$KV spec=$SPEC : $(docker logs "$NAME" 2>&1 | grep -iE 'error|failed|out of memory' | tail -1)"
  docker rm -f "$NAME" >/dev/null 2>&1
  exit 1
fi

AFTER=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
curl -s -m 600 -H 'Content-Type: application/json' \
  -d '{"model":"m","messages":[{"role":"user","content":"In one paragraph explain why the sky is blue, then list three colours of autumn leaves."}],"max_tokens":128,"temperature":0}' \
  "http://127.0.0.1:$PORT/v1/chat/completions" > /tmp/resp.json
python3 - "$PASSES" "$CTX" "$KV" "$SPEC" "$((AFTER-BEFORE))" <<'PY'
import json, sys
p, ctx, kv, spec, mem = sys.argv[1:6]
d = json.load(open('/tmp/resp.json'))
t = d.get('timings', {})
print("T=%s ctx=%-6s kv=%-5s mtp=%s  mem=%5s MiB  prefill=%6.1f tok/s  decode=%5.1f tok/s  answer=%d tok"
      % (p, ctx, kv, spec, mem, t.get('prompt_per_second') or 0,
         t.get('predicted_per_second') or 0, t.get('predicted_n') or 0))
PY
docker rm -f "$NAME" >/dev/null 2>&1
