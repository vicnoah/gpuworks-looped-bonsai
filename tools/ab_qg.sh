#!/bin/bash
# Teacher-forced A/B of the q/gate ordering: score the same text with
#   LOOP_QG_PERM=1  (delta wrapped from [q;gate] into head-interleaved order)
#   LOOP_QG_PERM=0  (delta added exactly as stored in the checkpoint)
# The variant with the lower NLL is the one whose row order matches the weights.
#
#   ./ab_qg.sh <image> [port] [ngl] [passes] [cache_dir]
set -u
IMG="${1:?image}"
PORT="${2:-18090}"
NGL="${3:-99}"
PASSES="${4:-3}"
CACHE_DIR="${5:-/home/vector/loopcache3}"
TEXT_FILE="${TEXT_FILE:-/home/vector/loopbuild2/ab_text.txt}"
GPU="${GPU:-1}"
GGUF_NAME="Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-loop${PASSES}-ws.gguf"

score() {
  local perm="$1" name="ab$perm-$PORT"
  docker rm -f "$name" >/dev/null 2>&1
  docker run -d --name "$name" --gpus all \
    -e CUDA_VISIBLE_DEVICES="$GPU" \
    -e LOOP_PASSES="$PASSES" -e LOOP_QG_PERM="$perm" \
    -e GPUWORKS_API_PORT=8080 -e BONSAI_CTX=2048 -e BONSAI_SPECULATIVE=0 \
    -v "$CACHE_DIR":/cache -v /home/vector/base:/model:ro \
    -p "$PORT":8080 "$IMG" >/dev/null || { echo "docker run failed"; return 1; }

  for _ in $(seq 1 200); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && break
    docker ps --format '{{.Names}}' | grep -q "^$name$" || { echo "perm=$perm died"; docker logs "$name" 2>&1 | tail -12; return 1; }
    sleep 2
  done

  python3 - "$PORT" "$TEXT_FILE" "$perm" <<'PY'
import json, sys, urllib.request
port, path, perm = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read().strip()
req = {"prompt": text, "echo": True, "logprobs": 1, "max_tokens": 1, "temperature": 0.0}
r = urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:%s/v1/completions" % port,
    data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}), timeout=1800)
d = json.load(r)
lp = (d["choices"][0].get("logprobs") or {}).get("token_logprobs") or []
lp = [x for x in lp if x is not None][1:]   # first token has no context
n = len(lp)
if n == 0:
    print("perm=%s: no logprobs (echo unsupported?)" % perm)
else:
    s = sum(lp)
    print("perm=%s  scored_tokens=%d  mean_logprob=%.5f  nll=%.5f  ppl=%.4f"
          % (perm, n, s/n, -s/n, pow(2.718281828, -s/n)))
PY
  docker rm -f "$name" >/dev/null 2>&1
}

score 1
score 0
