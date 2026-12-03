#!/bin/bash
# One container, two measurements: real prefill on a long prompt, then decode.
# The short-prompt sweep is dominated by request latency, so this one feeds
# ~2.5k tokens and reads the server-side timings.
#
#   ./bench.sh <gguf> <ctx> [passes] [gpu] [kv] [spec]
set -u
GGUF="${1:?gguf}"
CTX="${2:-65536}"
PASSES="${3:-3}"
GPU="${4:-2}"
KV="${5:-q4_0}"
SPEC="${6:-1}"
PORT="${PORT:-18081}"
NAME="bench-$PORT"

docker rm -f "$NAME" >/dev/null 2>&1
SPEC_ARGS=""
[ "$SPEC" = "1" ] && SPEC_ARGS="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1"
BEFORE=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')

docker run -d --name "$NAME" --gpus all -e CUDA_VISIBLE_DEVICES="$GPU" -p "$PORT":8080 \
  -v /home/vector/loopbuild2/img/bin:/b:ro -v /home/vector/loopcache3:/cache:ro \
  nvidia/cuda:12.8.1-runtime-ubuntu22.04 bash -lc \
  "LD_LIBRARY_PATH=/b exec /b/llama-server -m /cache/$(basename "$GGUF") \
     -ngl 99 -fa on -c $CTX -np 1 --alias m --host 0.0.0.0 --port 8080 --jinja \
     --cache-type-k $KV --cache-type-v $KV --temp 0.6 -b 2048 -ub 512 $SPEC_ARGS" >/dev/null

ok=0
for _ in $(seq 1 150); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && { ok=1; break; }
  docker ps --format '{{.Names}}' | grep -q "^$NAME$" || break
  sleep 2
done
if [ "$ok" != 1 ]; then
  echo "FAIL $(basename "$GGUF") ctx=$CTX: $(docker logs "$NAME" 2>&1 | grep -iE 'error|failed|out of memory' | tail -1)"
  docker rm -f "$NAME" >/dev/null 2>&1
  exit 1
fi
AFTER=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')

python3 - "$PORT" "$PASSES" "$CTX" "$KV" "$SPEC" "$((AFTER-BEFORE))" <<'PY'
import json, sys, urllib.request, random
port, p, ctx, kv, spec, mem = sys.argv[1:7]
random.seed(7)
# ~2.5k tokens of prose so prefill is not measuring latency
para = ("The looped transformer repeats a block of layers and lets each pass write "
        "into a shared workspace, so depth grows without growing the parameter count. "
        "A cross pass mixer decides how much of the previous pass should survive, and "
        "a low rank adapter lets every pass specialise without touching the base weights. ")
text = "Summarise the following notes.\n\n" + para * 90 + "\n\nSummary:"
req = {"model": "m", "prompt": text, "max_tokens": 160, "temperature": 0}
r = urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:%s/v1/completions" % port,
    data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}), timeout=1800)
t = json.load(r).get("timings", {})
print("T=%s ctx=%-6s kv=%-5s mtp=%s mem=%5sMiB  prefill=%6.1f tok/s (%d tok)  decode=%5.1f tok/s (%d tok)"
      % (p, ctx, kv, spec, mem, t.get("prompt_per_second") or 0, t.get("prompt_n") or 0,
         t.get("predicted_per_second") or 0, t.get("predicted_n") or 0))
PY
docker rm -f "$NAME" >/dev/null 2>&1
