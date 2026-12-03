#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 — 无状态环面代数 (T^D = (Z/256)^D)
================================================
全部函数均为纯函数、无状态、无激活函数、无 torch.nn 依赖，只做整数环面上的
加/减/距离/核权重与正交脉冲基构造。所有坐标与隐状态在对外边界严格为 int8，
位移 v 的唯一硬界为 [-127, 127]。

核心约定：
  * 环面差值统一走 `torus_diff`（模 256 有符号最短差，返回 int16 避免溢出）；
  * 环面加法统一走 `torus_add`（模 256 回绕，返回 int8）；
  * 绝不使用普通 float 减法直接处理坐标，否则破坏环面拓扑。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

TORUS_MOD = 256
TORUS_HALF = 128
V_MIN = -127
V_MAX = 127


def torus_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """环面有符号最短差 delta = a - b (mod 256)，落在 [-128, 127]，返回 int16。"""
    return (a.to(torch.int16) - b.to(torch.int16) + TORUS_HALF) % TORUS_MOD - TORUS_HALF


def torus_add(h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """环面加法 h + delta (mod 256)，返回 int8（结果天然落在 [-128, 127]）。"""
    summed = h.to(torch.int32) + delta.to(torch.int32) + TORUS_HALF
    return (summed % TORUS_MOD - TORUS_HALF).to(torch.int8)


def clamp_v_int8(v: torch.Tensor) -> torch.Tensor:
    """把连续位移四舍五入并夹到 int8 唯一硬界 [-127, 127]。"""
    return torch.round(v).clamp(V_MIN, V_MAX).to(torch.int8)


def torus_l2_sq(delta: torch.Tensor) -> torch.Tensor:
    """环面差值的欧氏平方范数（float32），shape 去掉最后一维。"""
    return (delta.to(torch.float32) ** 2).sum(dim=-1)


def isotropic_kernel_weights(delta: torch.Tensor, radius: float, eps: float = 1e-6) -> torch.Tensor:
    """
    紧支撑光滑各向同性核：令 r = ||delta|| / radius，返回 clamp(1 - r, min=0)^2。

    性质：r = 0 -> w = 1；r = 0.5 -> w = 1/4；r >= 1 -> w = 0。
    无全局归一化分母、无 Softmax，因此天然零规模效应（邻居数量不影响单颗权重）。
    """
    r = torch.sqrt(torus_l2_sq(delta) + eps) / float(radius)
    return torch.clamp(1.0 - r, min=0.0) ** 2


def _sylvester_hadamard(order: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """递归构造 order 阶 Sylvester Hadamard 矩阵（order 必须是 2 的幂）。"""
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < order:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h


def make_hadamard_pulses(
    num_symbols: int,
    dim: int,
    amplitude: int = 32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    构造 num_symbols 条两两正交的环面脉冲位移，返回 int8 [num_symbols, dim]。

    取 M = 2^ceil(log2(max(num_symbols + 1, dim))) 阶 Sylvester Hadamard，
    跳过全 +1 的第 0 行（常数行），取第 1..num_symbols 行、前 dim 列，乘以 amplitude。
    正交性保证不同符号的脉冲在同一坐标系中互不混淆（零人工端口语义）。
    """
    if num_symbols < 1:
        raise ValueError("num_symbols 必须 >= 1")
    if dim < 1:
        raise ValueError("dim 必须 >= 1")
    target = max(int(num_symbols) + 1, int(dim))
    order = 1
    while order < target:
        order *= 2
    hadamard = _sylvester_hadamard(order, device=device)
    rows = hadamard[1 : int(num_symbols) + 1, : int(dim)]
    amp = int(max(1, min(int(amplitude), V_MAX)))
    return (rows * amp).to(torch.int8)


def make_hadamard_basis(
    dim: int, amplitude: int = 32, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    构造 dim 阶 Sylvester Hadamard 满正交基，返回 int8 [dim, dim]（每行元素全为 ±amplitude）。

    零人工端口语义：行 0 为全 +1 常数行；行 1..V 供静态输入脉冲 `e(c)` 领用（见
    `make_hadamard_pulses`）；其余行与行 0 一起张成与**全部输入脉冲严格正交**的内部
    状态子空间 S_perp —— 冷启动轨迹可在这片空闲正交维里自由生长而永不与脉冲混淆。
    """
    if int(dim) < 1 or (int(dim) & (int(dim) - 1)) != 0:
        raise ValueError("dim 必须是 2 的幂（Sylvester Hadamard 阶数约束）")
    hadamard = _sylvester_hadamard(int(dim), device=device)
    amp = int(max(1, min(int(amplitude), V_MAX)))
    return (hadamard * amp).to(torch.int8)


def split_orthogonal_basis(
    dim: int,
    num_symbols: int,
    amplitude: int = 32,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    把 dim 维 Hadamard 满正交基拆成 (输入脉冲行 [V, D], 空闲正交行 [D-V, D])。

    脉冲只按符号下标顺序领用第 1..V 行，剩余全部维度无条件留给内部隐状态，
    绝不为任何维度编号赋予固定语义（红线：严禁人为硬塞语义）。
    """
    basis = make_hadamard_basis(dim, amplitude=amplitude, device=device)
    free_idx = [0] + [i for i in range(int(num_symbols) + 1, int(dim))]
    return basis[1 : int(num_symbols) + 1], basis[free_idx]


def pairwise_torus_distances(coords: torch.Tensor) -> torch.Tensor:
    """给定 int8 [N, D] 坐标，返回两两环面欧氏距离矩阵 float32 [N, N]（索引距离计算复用）。"""
    delta = torus_diff(coords[:, None, :], coords[None, :, :])
    return torch.sqrt(torus_l2_sq(delta) + 1e-12)
