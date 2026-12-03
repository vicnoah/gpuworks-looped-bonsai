import yaml

d = yaml.safe_load(open("inference-template-looped.yaml", encoding="utf-8"))
m = d["models"][0]
print("model:", m["model_id"], "ctx:", m["context_length"])
for s in m["specs"]:
    env = s["env"]
    print("%-34s ctx=%-7s passes=%s mtp=%s accept=%s"
          % (s["name"], env["BONSAI_CTX"], env["LOOP_PASSES"],
             env["BONSAI_SPECULATIVE"],
             s["placement"]["resolver"].strip().splitlines()[-1].strip()))
