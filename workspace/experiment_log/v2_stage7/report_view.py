import json

with open(r"workspace/experiment_log/v2_stage7/report.json", encoding="utf-8") as fh:
    data = json.load(fh)
exp = data["exp_7"]
t2 = exp["T2_compositional_generalization"]
t3 = exp["T3_context_bifurcation"]
for name, block in (("T2", t2), ("T3", t3)):
    print("==", name, "keys:", list(block.keys()))
    for key, value in block.items():
        if isinstance(value, dict):
            inner = {k: v for k, v in value.items() if not isinstance(v, list)}
            print("  ", key, json.dumps(inner, ensure_ascii=False)[:300])
            for k, v in value.items():
                if isinstance(v, list):
                    print("   ", key, ".", k, "len", len(v))
        elif isinstance(value, list):
            print("  ", key, "list len", len(value), json.dumps(value, ensure_ascii=False)[:300])


