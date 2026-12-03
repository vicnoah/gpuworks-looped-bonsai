import json, sys, urllib.request

prompt = sys.argv[1]
maxtok = int(sys.argv[2]) if len(sys.argv) > 2 else 140
ports = sys.argv[3:] or ["18085", "18086"]

for port in ports:
    req = {"model": "m", "messages": [{"role": "user", "content": prompt}],
           "max_tokens": maxtok, "temperature": 0, "logprobs": True, "top_logprobs": 1}
    try:
        r = urllib.request.urlopen(urllib.request.Request(
            "http://127.0.0.1:%s/v1/chat/completions" % port,
            data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}),
            timeout=1200)
        d = json.load(r)
    except Exception as e:
        print("port %s FAILED: %r" % (port, e))
        continue
    c = d["choices"][0]["message"]
    body = (c.get("content") or "").strip()
    think = (c.get("reasoning_content") or "").strip()
    lp = (d["choices"][0].get("logprobs") or {}).get("content") or []
    vals = [x["logprob"] for x in lp if x.get("logprob") is not None]
    m = sum(vals) / len(vals) if vals else float("nan")
    t = d.get("timings", {})
    print("=" * 70)
    print("port %s   n=%d  mean_logprob=%s  tg=%.1f tok/s"
          % (port, len(vals), ("%.4f" % m) if vals else "-", t.get("predicted_per_second") or 0))
    if think:
        print("[think] %s" % think[:400].replace("\n", " "))
    print("[answer] %s" % (body[:700] if body else "(empty)"))
