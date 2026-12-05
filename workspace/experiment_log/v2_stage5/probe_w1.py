"""Stage-5 局部探针（仅本地 CPU 诊断用，非交付物）。"""
import sys
import time

import torch

sys.path.insert(0, r"F:\Penrose")
import test_remote as tr  # noqa: E402

dev = torch.device("cpu")

t0 = time.time()
w1 = tr._v22_exp_w1(dev)
print("W1 wall", round(time.time() - t0, 2))
for name in ("wavepacket_diffused", "wavepacket_no_diffusion", "bitplane_forest"):
    row = w1[name]
    keys = [
        "train_rel_err",
        "heldout_total_rel_err",
        "heldout_wave_rel_err",
        "heldout_oblique_rel_err",
        "heldout_xor_rel_err",
        "heldout_max_abs_err",
    ]
    keys += [k for k in ("packets", "localized_packets", "focused_packets") if k in row]
    keys += [k for k in ("noise_omega_zero_frac", "noise_a_zero_frac", "noise_kappa_zero_frac") if k in row]
    print(f"--- {name}")
    for k in keys:
        v = row[k]
        print(f"    {k:26s} {v if isinstance(v, (int, str)) else round(float(v), 8)}")
print("verdict", w1["verdict"])
print("ablation_delta", round(w1["diffusion_ablation_diffused_minus_flat"] if "diffusion_ablation_diffused_minus_flat" in w1 else w1["diffusion_ablation_delta"], 6))

layer = w1["layer"]
print("--- packet composition")
for m in range(len(layer)):
    k = [(d, round(float(layer.kappa_axis[m, d]), 2)) for d in range(layer.dim) if layer.kappa_axis[m, d] != 0]
    o = [(d, int(layer.omega[m, d])) for d in range(layer.dim) if layer.omega[m, d] != 0]
    a = [(r, [(d, int(layer.oblique_a[m, r, d])) for d in range(layer.dim) if layer.oblique_a[m, r, d] != 0], round(float(layer.kappa_obl[m, r]), 3)) for r in range(layer.num_oblique) if layer.kappa_obl[m, r] != 0]
    w = [round(float(layer.weights[m, c].hypot(layer.weights[m + len(layer), c])), 2) for c in range(3)]
    print(f"  pkt{m:2d} omega={o} kappa={k} obl={a} |W(0,1,2)|={w}")
