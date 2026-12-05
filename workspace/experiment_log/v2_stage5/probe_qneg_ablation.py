"""Round-9 决定性消融脚本快照（Stage-5 W4：MDL × actAx × q_neg 因子正交）。

归档来源：`%TEMP%\\diag_r8c.py`（本地 CPU 单次运行，输出 = `probe_qneg_ablation_run9.txt`）。
运行方式（仓库根目录）：
    python workspace/experiment_log/v2_stage5/probe_qneg_ablation.py
结论：`4b_ineg_only_MDL` / `4c_actAx+ineg_MDL` 均 heldout 8/8（20 包、drift 0.0、max_s2 2.508）；
      W1/W2/W3 在该配置下全绿且与 Round-8 逐位相同。`actAx` 与 `q_neg` 同时开启不产生差异
      ⇒ 正式实现只采纳 `q_neg`（见 `penrose_v2/wavepacket_mpu.py` 候选 C′）。
"""
import math, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from test_remote import (
    _v22_sequence_pairs, V22_HELDOUT_SEQUENCES, _v22_closed_loop, _v22_task_label,
    V22_SYM_VAL, torus_diff, _v22_exp_w1, _v22_exp_w2, _v22_exp_w3
)
import penrose_v2.wavepacket_mpu as wmpu
from penrose_v2.wavepacket_mpu import DiffusionWavepacketTrainer, PI_OVER_MOD

dim = 16
all_seqs = [(m, a, b) for m in (0, 1) for a in (2, 3, 4, 5) for b in (2, 3, 4, 5)]
held = [tuple(int(v) for v in s) for s in V22_HELDOUT_SEQUENCES]
train_seqs = [s for s in all_seqs if s not in held]
u_p, v_p = _v22_sequence_pairs(train_seqs, dim=dim)

out = []

def fc_layer(layer):
    rows = []
    for i in range(len(layer)):
        om = [(d, int(round(float(layer.omega[i, d])))) for d in range(layer.dim) if 0.5 < abs(float(layer.omega[i, d]))]
        ka = [(d, round(float(layer.kappa_axis[i, d]), 2)) for d in range(layer.dim) if 1e-3 < float(layer.kappa_axis[i, d])]
        ob = [([(d, int(round(float(layer.oblique_a[i, r, d])))) for d in range(layer.dim) if 0.5 < abs(float(layer.oblique_a[i, r, d]))], round(float(layer.kappa_obl[i, r]), 2)) for r in range(layer.num_oblique) if 1e-3 < float(layer.kappa_obl[i, r])]
        ct = [(d, round(float(layer.centers[i, d]), 1)) for d in range(layer.dim) if 1e-3 < float(layer.kappa_axis[i, d]) or any(0.5 < abs(float(layer.oblique_a[i, r, d])) for r in range(layer.num_oblique) if 1e-3 < float(layer.kappa_obl[i, r]))]
        gg = int(bool(layer.geometric_gate[i]))
        rows.append(f'  P{i:02d} G={gg} om={om} ka={ka} ob={ob} c={ct}')
    return rows

class ProtoTrainer(DiffusionWavepacketTrainer):
    def __init__(self, *args, use_act_ax=True, use_ineg=True, **kwargs):
        super().__init__(*args, **kwargs)
        self._use_act_ax = use_act_ax
        self._use_ineg = use_ineg

    def _candidates(self, layer, u_u, resid, sigma):
        cands, parts = super()._candidates(layer, u_u, resid, sigma)
        u64 = u_u.to(torch.float64)
        zero_d = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        zero_a = torch.zeros((self.num_oblique, self.dim), dtype=torch.float64, device=self.device)
        zero_k = torch.zeros((self.num_oblique,), dtype=torch.float64, device=self.device)
        freqs = [f for f in (1, 2, 3, 4, 8) if sigma <= 0.0 or 0.05 <= math.exp(-0.5 * (float(sigma) * (2*math.pi/256) * float(f)) ** 2)] or [1]
        active = self._active_dims if self._active_dims is not None else torch.ones(self.dim, dtype=torch.bool, device=self.device)
        vglob = [d for d in range(self.dim) if bool(active[d].item())]

        if self._use_act_ax:
            pool = self._scan_axis(u64, resid, freqs, top_k=len(vglob)*len(freqs), dims=vglob)
            cnt = {}
            for _sc, f, d in pool:
                if cnt.get(d, 0) < 2:
                    cnt[d] = cnt.get(d, 0) + 1
                    om = zero_d.clone(); om[d] = float(f)
                    cands.append({'center': zero_d.clone(), 'omega': om, 'kappa_axis': zero_d.clone(), 'oblique_a': zero_a.clone(), 'kappa_obl': zero_k.clone(), 'geometric_gate': False})

        if self._use_ineg:
            i_star = int(torch.argmax((resid ** 2).sum(dim=1)).item())
            proj_star = (resid * resid[i_star].unsqueeze(0)).sum(dim=1)
            q_neg = torch.clamp(-proj_star, min=0.0).pow(2)
            if 2.0 <= self._effective_support(q_neg):
                i_neg = int(torch.argmax(q_neg).item())
                c_neg = u64[i_neg].clone()
                ones_n = torch.ones((int(u64.shape[0]),), dtype=torch.float64, device=self.device)
                g_dims = self._concentrated_dims(u64, q_neg, ones_n, active, top_k=2)
                slice_freqs = [f for f in freqs if f <= 4] or [1]
                for dg in g_dims:
                    kg, ok = self._geometric_kappa(u64, c_neg, sigma, (int(dg),))
                    if not ok: continue
                    wg = self._vacuum_env(kg[dg] * torch.sin(PI_OVER_MOD * (u64[:, dg] - c_neg[dg])).pow(2))
                    if self._effective_support(wg) < 1.5: continue
                    varying = self._varying_dims(u64, wg, exclude=(int(dg),))
                    r_sl = resid * wg.unsqueeze(-1)
                    cands.append({'center': c_neg.clone(), 'omega': zero_d.clone(), 'kappa_axis': kg.clone(), 'oblique_a': zero_a.clone(), 'kappa_obl': zero_k.clone(), 'geometric_gate': True})
                    seen = set()
                    for _sc, fc, dc in self._scan_axis(u64, r_sl, slice_freqs, top_k=6, dims=varying):
                        if (dc, fc) in seen: continue
                        seen.add((dc, fc))
                        om = zero_d.clone(); om[dc] = float(fc)
                        cands.append({'center': c_neg.clone(), 'omega': om, 'kappa_axis': kg.clone(), 'oblique_a': zero_a.clone(), 'kappa_obl': zero_k.clone(), 'geometric_gate': True})
                        if 4 <= len(seen): break
        return cands, parts

def run_w4(name, **kw):
    tr = ProtoTrainer(dim=dim, device='cpu', max_packets=24, sigma_schedule=(16.0, 8.0, 4.0, 0.0), eta_final=0.05, seed=0, **kw)
    layer, audit = tr.fit(u_p, v_p)
    def step(h): return layer.forward(h.unsqueeze(0), quantize_step=True)[0]
    tr_ok = sum(1 for s in train_seqs if _v22_closed_loop(step, s, dim=dim, device=torch.device('cpu'))['emitted'] == [_v22_task_label(*s)])
    he_res = [(s, _v22_closed_loop(step, s, dim=dim, device=torch.device('cpu'))['emitted'] == [_v22_task_label(*s)]) for s in held]
    he_ok = sum(1 for _, ok in he_res if ok)
    fails = [s for s, ok in he_res if not ok]
    drifts = [float(_v22_closed_loop(step, s, dim=dim, device=torch.device('cpu'))['max_stall_drift']) for s in list(train_seqs)+list(held)]
    # s2 audit
    max_s2_err = 0.0
    s2_lines = []
    for m, a, b in held:
        s2 = torch.zeros(dim, dtype=torch.int8)
        s2[0], s2[1], s2[2], s2[4] = V22_SYM_VAL[b], V22_SYM_VAL[m], V22_SYM_VAL[a], 96
        y = _v22_task_label(m, a, b)
        tgt = torch.zeros(dim, dtype=torch.int8)
        tgt[3], tgt[4] = (-64 if y == 0 else 64), -96
        want = torus_diff(tgt, s2).to(torch.float64)
        got = layer.forward(s2.unsqueeze(0))[0]
        err = (got - want).abs()
        me = float(err.max().item())
        if max_s2_err < me: max_s2_err = me
        s2_lines.append(f'    {(m,a,b)} max_err={me:.3f} err5={[round(float(x),3) for x in err[:5]]}')
    out.append(f'{name:24s} pkts={len(layer):2d} rel={audit["final_clean_rel_err"]:.2e} tr={tr_ok}/24 held={he_ok}/8 drift={max(drifts)} max_s2={max_s2_err:.3f} fails={fails}')
    if 7 <= he_ok:
        out.extend(s2_lines)
        out.extend(fc_layer(layer))
    return layer

run_w4('4a_actAx_only_MDL', use_act_ax=True, use_ineg=False)
run_w4('4b_ineg_only_MDL', use_act_ax=False, use_ineg=True)
run_w4('4c_actAx+ineg_MDL', use_act_ax=True, use_ineg=True)

# Check W1, W2, W3 with 4a/4b/4c (specifically whichever minimal one got 8/8)
# Let's test 4c on W1, W2, W3 by temporarily monkeypatching in memory only
import test_remote as trmod
orig_cls = trmod.DiffusionWavepacketTrainer
class PatchedTrainer(ProtoTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, use_act_ax=True, use_ineg=True, **kwargs)
trmod.DiffusionWavepacketTrainer = PatchedTrainer
dev = torch.device('cpu')
w1 = _v22_exp_w1(dev)
w2 = _v22_exp_w2(dev)
w3 = _v22_exp_w3(dev, w1)
out.append('\n=== W1/W2/W3 CHECK (actAx+ineg+MDL) ===')
out.append(f'W1 pass={w1["pass"]} rel={w1["wavepacket_diffused"]["heldout_total_rel_err"]:.3e} flat={w1["wavepacket_no_diffusion"]["heldout_total_rel_err"]:.3e} delta={w1["diffusion_ablation_delta"]:+.3e} pkts={w1["wavepacket_diffused"]["packets"]} nz={w1["wavepacket_diffused"]["noise_omega_zero_frac"]} verdict={w1["verdict"]}')
out.append(f'W2 pass={w2["pass"]} macro={w2["macro_heldout_rel_err"]:.3e} spec={w2["special_rel_err"]:.3e} vac={w2["localized_vacuum_max_abs"]} pkts={w2["packets"]} loc={w2["localized_packet_count"]} verdict={w2["verdict"]}')
out.append(f'W3 pass={w3["pass"]} wrap={w3["wrap_max_abs_err"]:.3e} perm={w3["perm_dup_max_abs_diff"]} id={w3["identity_err"]:.3e} verdict={w3["verdict"]}')

open(os.path.join(os.environ['TEMP'], 'diag_r8c.txt'), 'w', encoding='utf-8').write('\n'.join(out))