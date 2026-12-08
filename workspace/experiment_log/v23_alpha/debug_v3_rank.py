import itertools
import sys

sys.path.insert(0, ".")

import torch

import probe_v23_alpha as P

device = "cpu"
true_field = P._v3_true_field(device)

u_b = P._v3_samples(24, 0)
u_c = P._v3_samples(16, -64)
print("b rows uniq", len({tuple(int(x) for x in r) for r in u_b.tolist()}), "/24")
print("c rows uniq", len({tuple(int(x) for x in r) for r in u_c.tolist()}), "/16")

for name, u in (("A", torch.cat([P._v3_samples(16, 64), u_b], 0)), ("B", torch.cat([u_b, u_c], 0))):
    names = ["d", "e", "f", "junk_1"] if name == "A" else ["e", "f", "g", "junk_2"]
    pool, keys = P.TwoLevelKnowledgeLedger(P.DIM, device=device).build_canonical_atom_union(
        [P._v3_layer(device, names)]
    )
    phi = pool.features(u)
    sv = torch.linalg.svdvals(phi)
    print(name, "phi", tuple(phi.shape), "sv", [round(float(x), 4) for x in sv.tolist()])
    # 逐列检查两两是否完全相同 / 成比例
    cols = [phi[:, j] for j in range(phi.shape[1])]
    for i, j in itertools.combinations(range(len(cols)), 2):
        ni = float(cols[i].norm())
        nj = float(cols[j].norm())
        if ni < 1e-9 or nj < 1e-9:
            continue
        cos_sim = float((cols[i] * cols[j]).sum()) / (ni * nj)
        if abs(cos_sim) > 0.999:
            print("   collinear cols", i, j, "cos", round(cos_sim, 6), names)
    print("   true target norms per dim",
          [round(float(x), 2) for x in P._v3_targets(true_field, u).norm(dim=0).tolist()])
