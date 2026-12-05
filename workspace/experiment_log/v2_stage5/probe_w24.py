"""Stage-5 W2/W4 取证探针（本地只读诊断，不修改任何源码）。"""
import sys

import torch

sys.path.insert(0, r"F:\Penrose")
import test_remote as tr  # noqa: E402
from penrose_v2 import wavepacket_mpu as wm  # noqa: E402

records = []
_orig_fit = wm.DiffusionWavepacketTrainer.fit


def _patched_fit(self, u, v):
    layer, audit = _orig_fit(self, u, v)
    records.append((audit, layer))
    return layer, audit


wm.DiffusionWavepacketTrainer.fit = _patched_fit
tr.DiffusionWavepacketTrainer = wm.DiffusionWavepacketTrainer

dev = torch.device("cpu")
lines = []


def emit(text):
    lines.append(str(text))


for name, fn in (("W2", tr._v22_exp_w2), ("W4", tr._v22_exp_w4)):
    records.clear()
    res = fn(dev)
    emit(f"########## {name} ##########")
    for key in ("train_rel_err", "macro_heldout_rel_err", "special_rel_err",
                "localized_packet_count", "focused_packet_count", "packets",
                "wavepacket_train_correct", "wavepacket_heldout_correct",
                "max_stall_drift", "verdict"):
        if key in res:
            emit(f"  {key:26s} {res[key]}")
    for audit, layer in records:
        emit(f"  --- fit dim={audit['dim']} uniq={audit['unique_samples']} "
             f"packets={audit['packets']} final_rel={audit['final_clean_rel_err']:.6g}")
        for st in audit["stages"]:
            emit(f"      stage {st['stage']} sigma={st['sigma']:6.1f} grown={st['grown']} "
                 f"pkts={st['packets']:2d} clean_rel={st['clean_rel_err']:.6g} "
                 f"varpro={st['varpro'].get('sigma')} best={st['varpro'].get('best_loss')}")
        dim = layer.dim
        for m in range(len(layer)):
            k = [(d, round(float(layer.kappa_axis[m, d]), 2)) for d in range(dim)
                 if layer.kappa_axis[m, d] != 0]
            o = [(d, int(layer.omega[m, d])) for d in range(dim) if layer.omega[m, d] != 0]
            a = [(r, [(d, int(layer.oblique_a[m, r, d])) for d in range(dim)
                      if layer.oblique_a[m, r, d] != 0],
                  round(float(layer.kappa_obl[m, r]), 3))
                 for r in range(layer.num_oblique) if layer.kappa_obl[m, r] != 0]
            c = [round(float(x), 1) for x in layer.centers[m][:6].tolist()]
            wn = [round(float(layer.weights[m, cc].hypot(layer.weights[m + len(layer), cc])), 2)
                  for cc in range(3)]
            emit(f"      pkt{m:2d} c={c} omega={o} kappa={k[:4]} obl={a} |W|={wn}")

text = "\n".join(lines)
with open(r"F:\Penrose\workspace\console\probe_w24.txt", "w", encoding="utf-8") as f:
    f.write(text)
print(text)
