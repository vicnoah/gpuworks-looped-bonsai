"""Exact teacher-forced NLL over a fixed text, one position per request.

The public endpoints do not echo prompt logprobs, so we walk the text token by
token: tokenize once, then for each position ask for a 1-token completion with
n_probs=K and read the probability the model assigns to the *actual* next token
from the top-K list. With cache_prompt the server only evaluates the new token,
so N positions cost roughly N decodes.
"""
import json, sys, urllib.request, math

port = sys.argv[1]
path = sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 240
TOPK = 150


def post(ep, body, timeout=1800):
    r = urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:%s%s" % (port, ep),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}), timeout=timeout)
    return json.load(r)


text = open(path, encoding="utf-8").read().strip()
ids = post("/tokenize", {"content": text, "add_special": False})["tokens"]
ids = ids[:limit]
print("port %s  tokens=%d" % (port, len(ids)))

tot, hit, miss = 0.0, 0, 0
for L in range(1, len(ids)):
    d = post("/completion", {"prompt": ids[:L], "n_predict": 1, "temperature": 0,
                             "n_probs": TOPK, "cache_prompt": True})
    cp = d.get("completion_probabilities") or []
    if not cp:
        miss += 1
        continue
    want = ids[L]
    found = None
    for p in cp[0].get("top_logprobs") or []:
        if p.get("id") == want:
            found = p.get("logprob")
            break
    if found is None:
        miss += 1
        continue
    tot += found
    hit += 1

if hit:
    print("scored=%d  miss=%d  mean_nll=%.5f  ppl=%.4f"
          % (hit, miss, -tot / hit, math.exp(-tot / hit)))
else:
    print("scored=0 miss=%d (raise TOPK or check /completion)" % miss)
