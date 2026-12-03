#!/usr/bin/env python3
"""One-shot quality smoke: POST a fixed question, print answer + timings."""
import json
import sys
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "8080"
PROMPT = (
    "A train travels 240 km in 3 hours, then 180 km in 2 hours. "
    "What is the average speed for the whole trip? Give the number."
)
body = {
    "model": "m",
    "messages": [{"role": "user", "content": PROMPT}],
    "max_tokens": 400,
    "temperature": 0,
}
req = urllib.request.Request(
    "http://127.0.0.1:%s/v1/chat/completions" % PORT,
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
d = json.load(urllib.request.urlopen(req, timeout=900))
m = d["choices"][0]["message"]
t = d.get("timings", {})
print("content :", (m.get("content") or "").strip()[:300])
print("reason  :", len(m.get("reasoning_content") or ""), "chars")
print("pp %.1f tok/s  tg %.1f tok/s  n=%s"
      % (t.get("prompt_per_second") or 0, t.get("predicted_per_second") or 0,
         t.get("predicted_n")))
