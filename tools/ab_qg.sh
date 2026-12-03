#!/bin/bash
# Teacher-forced A/B on the q/gate ordering: score a fixed text with
#   perm=1  (delta permuted [q;gate] -> head-interleaved)
#   perm=0  (delta added as stored)
# The variant with the lower NLL is the one whose layout matches the checkpoint.
#
#   ./ab_qg.sh [port]
set -u
PORT="${1:-18090}"
GPU="${GPU:-1}"
TEXT_FILE="${TEXT_FILE:-/home/vector/loopbuild2/ab_text.txt}"
GGUF="${GGUF:-/cache/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-loop3-ws.gguf}"

score() {  # $1 = LOOP_QG_PERM
  local perm="$1" name="ab-$1-$PORT"
  docker rm -f "$name" >/dev/null 2>&1
  docker run -d --name "$name" \
    -e LOOP_PASSES=3 -e LOOP_QG_PERM="$perm" \
    -v /home/vector/loopbuild2/cpu:/b:ro \
    -v /home/vector/loopcache3:/cache:ro \
    -v /home/vector/loopbuild2:/work:ro \
    -p "$PORT":8080 ubuntu:24.04 \
    bash -lc "LD_LIBRARY_PATH=/b exec /b/llama-server -m $GGUF -c 2048 -t 48 -ngl 0 \
      --host 0.0.0.0 --port 8080 --alias m --no-warmup" >/dev/null

  for _ in $(seq 1 150); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && break
    docker ps --format '{{.Names}}' | grep -q "^$name$" || { echo "perm=$perm: died"; docker logs "$name" 2>&1 | tail -15; return 1; }
    sleep 2
  done

  python3 - "$PORT" "$TEXT_FILE" "$perm" <<'PY'
import json, sys, urllib.request
port, path, perm = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
req = {"prompt": text, "echo": True, "logprobs": 1, "n_predict": 0, "temperature": 0.0, "cache_prompt": False}
r = urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:%s/completion" % port,
    data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}), timeout=900)
d = json.load(r)
probs = d.get("completion_probabilities") or []
vals = []
for i, t in enumerate(probs):
    lp = t.get("logprob")
    if i == 0 or lp is None:
        continue
    vals.append(lp)
n = len(vals)
print("perm=%s tokens=%d  mean_logprob=%.5f  nll=%.5f  ppl=%.3f" %
      (perm, n, sum(vals)/max(n,1), -sum(vals)/max(n,1), pow(2.718281828, -sum(vals)/max(n,1))))
PY
  docker rm -f "$name" >/dev/null 2>&1
}

score 1
score 0
