import json, sys, urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "8080"
prompt = sys.argv[2] if len(sys.argv) > 2 else "17*23 = ? Answer with the number only."
maxtok = int(sys.argv[3]) if len(sys.argv) > 3 else 256

req = {"model": "m", "messages": [{"role": "user", "content": prompt}],
       "max_tokens": maxtok, "temperature": 0}
r = urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:%s/v1/chat/completions" % port,
    data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}), timeout=1200)
d = json.load(r)
c = d["choices"][0]["message"]
print("content   :", repr((c.get("content") or ""))[:300])
print("reasoning :", len(c.get("reasoning_content") or ""), "chars")
t = d.get("timings", {})
print("pp %.1f tok/s (%s tok)   tg %.1f tok/s (%s tok)"
      % (t.get("prompt_per_second") or 0, t.get("prompt_n"),
         t.get("predicted_per_second") or 0, t.get("predicted_n")))
