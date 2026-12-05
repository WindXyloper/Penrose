"""把 v2_stage5/report.json 压成人类可读摘要（本地诊断用）。"""
import json
import io

P = r"F:\Penrose\workspace\experiment_log\v2_stage5\report.json"
with io.open(P, "r", encoding="utf-8") as f:
    rep = json.load(f)

out = io.StringIO()
w = out.write
w(f"stage_pass={rep['stage_pass']}  wall={rep['_meta']['wall_seconds']}\n")
e5 = rep["exp_5"]
w(f"verdict={json.dumps(e5['verdict'], ensure_ascii=False)}\n")

w("\n== W1 ==\n")
w1 = e5["w1"]
for name in ("wavepacket_diffused", "wavepacket_no_diffusion", "bitplane_forest"):
    w(f"-- {name}\n")
    for k, v in w1[name].items():
        if isinstance(v, float):
            w(f"   {k:34s} {v:.8g}\n")
        elif isinstance(v, (int, str)):
            w(f"   {k:34s} {v}\n")
w(f"   diffusion_ablation_delta           {w1['diffusion_ablation_delta']:.6g}\n")
w(f"   verdict {json.dumps(w1['verdict'], ensure_ascii=False)}\n")

w("\n== W2 ==\n")
w2 = e5["w2"]
for k, v in w2.items():
    if k in ("verdict",):
        continue
    if isinstance(v, float):
        w(f"   {k:34s} {v:.8g}\n")
    elif isinstance(v, (int, str, bool)):
        w(f"   {k:34s} {v}\n")
w(f"   verdict {json.dumps(w2['verdict'], ensure_ascii=False)}\n")
w(f"   pass={w2.get('pass')}\n")

w("\n== W3 ==\n")
w3 = e5["w3"]
for k, v in w3.items():
    if k == "verdict":
        continue
    if isinstance(v, float):
        w(f"   {k:34s} {v:.8g}\n")
    elif isinstance(v, (int, str, bool)):
        w(f"   {k:34s} {v}\n")
w(f"   verdict {json.dumps(w3['verdict'], ensure_ascii=False)}\n")

w("\n== W4 ==\n")
w4 = e5["w4"]
for k, v in w4.items():
    if k in ("heldout_records", "train_records", "bitplane_forest", "verdict"):
        continue
    if isinstance(v, float):
        w(f"   {k:34s} {v:.8g}\n")
    elif isinstance(v, (int, str, bool)):
        w(f"   {k:34s} {v}\n")
w(f"   verdict {json.dumps(w4['verdict'], ensure_ascii=False)}\n")
bf = w4["bitplane_forest"]
w("   -- bitplane_forest\n")
for k in ("train_rel_err", "train_accuracy", "heldout_accuracy", "max_stall_drift", "trees"):
    w(f"      {k:31s} {bf[k]}\n")
w("   -- heldout records\n")
for rec in w4["heldout_records"]:
    w(
        f"      seq={rec['sequence']} exp={rec['expected']} got={rec['emitted']} "
        f"ok={rec['correct']} ticks={rec['ticks']} final_h={rec['final_h']}\n"
    )
w("   -- train failures (up to 6)\n")
nfail = 0
for rec in w4["train_records"]:
    if not rec["correct"]:
        nfail += 1
        if nfail <= 6:
            w(
                f"      seq={rec['sequence']} exp={rec['expected']} got={rec['emitted']} "
                f"ticks={rec['ticks']} final_h={rec['final_h']} trace={rec.get('pin_trace')}\n"
            )
w(f"      total train failures = {nfail} / {len(w4['train_records'])}\n")

text = out.getvalue()
with io.open(r"F:\Penrose\workspace\console\stage5_summary.txt", "w", encoding="utf-8") as f:
    f.write(text)
print(text)
