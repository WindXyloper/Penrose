#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一次性本地 CPU 冒烟：只验证 wavepacket_mpu 的数学契约（非实验结论）。"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from penrose_v2.wavepacket_mpu import (  # noqa: E402
    DiffusionWavepacketTrainer,
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)

torch.manual_seed(0)
D = 8
N = 48
u = torch.randint(-120, 121, (N, D), dtype=torch.int32).to(torch.int8)
u[:, 0] = (torch.arange(N, dtype=torch.int32) * 16 - 128).to(torch.int8)
v = torch.zeros((N, D), dtype=torch.float64)
v[:, 0] = 40.0 * torch.cos(2 * torch.pi * u[:, 0].to(torch.float64) / 256.0)

t0 = time.time()
trainer = DiffusionWavepacketTrainer(
    dim=D,
    device="cpu",
    max_packets=6,
    sigma_schedule=(8.0, 2.0, 0.0),
    mc_pairs=1,
    varpro_steps=3,
    seed=0,
)
layer, audit = trainer.fit(u, v)
print("fit_seconds", round(time.time() - t0, 2))
print("packets", len(layer), "final_rel", audit["final_clean_rel_err"])

pred = layer.forward(u)
print("forward_shape", tuple(pred.shape), "rel", float((v - pred).norm() / v.norm()))

# 环面周期严格零误差
h = torch.randint(-100, 100, (16, D), dtype=torch.int32).to(torch.int8)
z = torch.randint(-2, 3, (16, D), dtype=torch.int32)
h_wrap = (h.to(torch.int32) + 256 * z).to(torch.float64)
wrap_err = float((layer.forward(h) - layer.forward(h_wrap)).abs().max())
print("wrap_max_abs_err", wrap_err)

# 等效稠密关联矩阵恒等式
u_u, v_u = canonicalize_unique_samples(u, v)
a = layer.effective_coupling(u)
ident = float((a @ v_u - layer.forward(u)).abs().max())
print("identity_err", ident)

# 乱序 + 100x 重复严格零漂移
u_dup = torch.cat([u, u[:16].repeat(6, 1)], dim=0)
v_dup = torch.cat([v, v[:16].repeat(6, 1)], dim=0)
perm = torch.randperm(int(u_dup.shape[0]))
layer2, _ = DiffusionWavepacketTrainer(
    dim=D,
    device="cpu",
    max_packets=6,
    sigma_schedule=(8.0, 2.0, 0.0),
    mc_pairs=1,
    varpro_steps=3,
    seed=0,
).fit(u_dup[perm], v_dup[perm])
probe = torch.randint(-120, 121, (32, D), dtype=torch.int32).to(torch.int8)
print("perm_dup_max_abs_diff", float((layer.forward(probe) - layer2.forward(probe)).abs().max()))

# 局域粒子真空
vac = torch.randint(-120, 121, (32, D), dtype=torch.int32).to(torch.int8)
print(
    "localized_totals",
    layer.packet_kappa_total().tolist()[:8],
    "vac_max",
    float(layer.localized_forward(vac).abs().max()),
)

empty = TorusWavepacketLayer(D)
print("empty_forward", tuple(empty.forward(u).shape), "empty_features", tuple(empty.features(u).shape))
