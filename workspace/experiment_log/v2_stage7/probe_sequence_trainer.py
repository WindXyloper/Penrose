#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3 支柱 7 —— 纯 `stdin` 时序波包训练器（SequenceWavepacketTrainer）
============================================================================
Gap 1（原始字节流 → 内在轨迹 → 波包训练 → 自回归生成）与 Gap 2（多峰歧义
由上下文流形微扰分叉）的**唯一**训练入口。

零 Trie / 零手画中间坐标（用户第一性原理铁律）
----------------------------------------------
旧方案（`concept_growth.build_byte_transition_graph` 前缀 Trie + Moore 折叠）被彻底放弃：
前缀 Trie 是**静态前缀表**，它把「时序」写死在树结构里，既不能泛化、也不是读序涌现。
本模块改为：**时序 100% 由 `stdin` 先进先出的读取顺序驱动**——
同一台 `PenroseV2Machine`、同一个波包矢量场 `F_θ(h)`，只是被"多拍展开"地反复求值：

    拍 A（读拍）：  h_prev ∈ <listen>，F(h_prev) ≈ 0 ⇒ s_k = h_prev ⊕ round(F(h_prev) + e(x_k))
    拍 B（转拍）：  e_k = s_k ⊕ round(F(s_k))            ← 输出引脚在此拍被几何命中
    拍 C（落拍）：  r_k = e_k ⊕ round(F(e_k))            ← 回到 <listen>（h₀ = 0, h₁ = 0）
    拍 D（停顿拍）：F(r_k) ≈ 0 ⇒ 引擎自动 IDLE_WFI，空 stdin 停顿拍零漂移

所以一条 `N` 字节序列恰好 `4N` 拍；中间状态 `s_k / e_k / r_k` **全部由场自己长出来**，
脚本一个坐标都不画。硬件只固定两件事（真机 MMIO 引脚，绝非任务锚点）：

    * `dim 0` —— 总线就绪/选通线：`0` = <listen>，输出引脚恒要求 `dim0 = 0`（只做选通校验）；
    * `dim 1` —— 数据字节线：`0` = 无输出，`sequence_data_value(y)` = 吐出符号 y；
    * `dim 2..D-1` —— **完全自由的记忆维**（引脚掩码全 False！记什么、怎么记由动力学决定）。

交换律破缺（冷启动必需）
------------------------
环面加法 `⊕` 严格可交换：若 `F ≡ 0`，则 `"ab"` 与 `"ba"` 在数学上不可区分。
故初始化即放入**确定性弱初始载波**（`κ ≡ 0` 的纯波态原子，全局周期非线性）与
包络原子（在有界支撑内做局部门控），使 `F_0 ≢ 0`，读序差异得以在第一拍就分化。
载波中心由**脉冲表本身**（硬件常量）确定性生成，与语料统计、频次、顺序完全无关。

训练目标（全可微 · 零激活函数 · 零频次/零顺序效应）
----------------------------------------------------
    L = L_pin + L_noemit + L_ready + L_still + L_lattice
    * L_pin    : 应输出拍的 `e_k` 必须落在该符号的 <output> 引脚靶心（环面 sin² 距离）；
    * L_noemit : 不应输出拍的 `e_k` 必须远离**全部**输出引脚（hinge 推斥，零乱码）；
    * L_ready  : 每个 `r_k` 必须回到就绪线（`dim0 = 0, dim1 = 0`）；
    * L_still  : 每个 `r_k` 上必须 `‖F(r_k)‖² ≤ 0.1`（int8 舍入后严格 0 ⇒ 零停顿漂移）；
    * L_lattice: ω 向整格收敛（保证 `h → h + 256z` 严格周期，结晶后才真机可复现）。

语料先做 `sorted(set(...))` 去重排序 ⇒ 打乱顺序、任意序列复制 100 遍，参数逐 bit 一致。
收口：`snap_to_torus_lattice()` 格点结晶 → 交付**原生** `TorusWavepacketLayer`，
由 `PenroseV2Machine.attach_base_field(...)` 直接挂载，无需任何新引擎特性。
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .torus_math import clamp_v_int8, make_hadamard_pulses, torus_add, torus_diff
from .wavepacket_layer import TorusWavepacketLayer

MOD = 256.0
PI_OVER_MOD = math.pi / 256.0
_CHORD_SCALE = MOD / math.pi  # sin(πΔ/256) → 坐标单位的环面弦距
STILL_TOL_SQ = 0.1  # ‖Δ‖² ≤ 0.1 ⇒ |Δ| < 0.32 ⇒ int8 舍入严格 0（零停顿漂移）
BUS_READY_DIM = 0  # <listen> 就绪线：0 = 可接收下一字节
BUS_DATA_DIM = 1  # <output> 数据线：0 = 无输出，否则为符号电平


def wrap_torus(x: torch.Tensor) -> torch.Tensor:
    """把连续坐标卷回环面基本域 [0, 256)。"""
    return torch.remainder(x, MOD)


def circular_dist2(delta: torch.Tensor) -> torch.Tensor:
    """256 周期光滑距离平方（坐标单位）；零激活函数：`sin²` 的乘法平方。"""
    return (torch.sin(PI_OVER_MOD * delta) * _CHORD_SCALE) ** 2


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    """直通式量化：前向严格落在 int8 格点，反向恒等梯度（零激活函数）。"""
    return x + (torch.round(x) - x).detach()


def sequence_data_value(symbol: int) -> int:
    """
    数据线电平编码：符号 → `dim 1` 上的电平（间距 30，且全部远离 0 号空闲电平）。

    取值域 `20 + 30·s ≤ 110 < 127`，严格落在 int8 之内（零溢出风险）；
    `0` 恒表示「本拍无输出」，因此最小输出电平 20 与空闲电平至少相差 20（> 引脚半径 10）。
    """
    return int(20 + 30 * int(symbol))


def build_sequence_pulse_table(
    alphabet_size: int,
    dim: int,
    amplitude: int = 32,
    bus_dims: Tuple[int, ...] = (BUS_READY_DIM, BUS_DATA_DIM),
) -> torch.Tensor:
    """
    输入脉冲表 `e(c)`（硬件常量，零任务语义）。

    取 Sylvester Hadamard 正交行保证不同符号互不混淆，再把两条**总线维**置零：
    总线（就绪线 / 数据线）永远只由波包场自己写，于是"输出选通"绝不可能被输入脉冲伪造。
    """
    table = make_hadamard_pulses(int(alphabet_size), int(dim), amplitude=int(amplitude)).clone()
    for d in bus_dims:
        table[:, int(d)] = 0
    return table


class SequenceWavepacketTrainer:
    """
    纯 `stdin` 时序波包训练器：唯一产物是一个**原生** `TorusWavepacketLayer`。

    训练方式：把真机 4 拍算子（读拍 → 转拍 → 落拍 → 停顿拍）在连续环面上**多拍展开**，
    用 Adam 直接雕塑 `F_θ`（centers / omega / kappa_axis / weights），
    末段切到 int8 直通量化（前向与真机逐 bit 一致），最后 `snap_to_torus_lattice()` 结晶。
    """

    def __init__(
        self,
        dim: int = 16,
        num_packets: int = 40,
        num_oblique: int = 0,
        eta: float = 0.05,
        ridge: float = 1e-6,
        seed: int = 0,
        device: str = "cpu",
        weights_lr: float = 0.08,
        geometry_lr: float = 0.02,
        steps_continuous: int = 2000,
        steps_quantized: int = 400,
        pin_radius: float = 10.0,
        noemit_margin: float = 12.0,
        still_weight: float = 2.0,
        ready_weight: float = 5.0,
        ste_lr_scale: float = 0.15,
        integer_weight: float = 1e-2,
        kappa_init: float = 4.0,
        center_noise: float = 18.0,
        log_every: int = 0,
        verbose: bool = False,
    ) -> None:
        if int(dim) < 3:
            raise ValueError("dim 必须 >= 3（dim0/dim1 为硬件总线，其余为自由记忆维）")
        self.dim = int(dim)
        self.num_packets = int(num_packets)
        self.num_oblique = int(max(0, num_oblique))
        self.eta = float(eta)
        self.ridge = float(ridge)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.weights_lr = float(weights_lr)
        self.geometry_lr = float(geometry_lr)
        self.steps_continuous = int(steps_continuous)
        self.steps_quantized = int(steps_quantized)
        self.pin_radius = float(pin_radius)
        self.noemit_margin = float(noemit_margin)
        self.still_weight = float(still_weight)
        self.ready_weight = float(ready_weight)
        self.ste_lr_scale = float(ste_lr_scale)
        self.integer_weight = float(integer_weight)
        self.kappa_init = float(kappa_init)
        self.center_noise = float(center_noise)
        self.log_every = int(log_every)
        self.verbose = bool(verbose)

    # ------------------------------------------------------------------ 结构
    def _init_layer(self, pulse_table: torch.Tensor, alphabet_size: int) -> TorusWavepacketLayer:
        """
        确定性初始化（只读硬件脉冲表，零语料统计）：

        * 偶数行 —— **纯载波**（κ ≡ 0）：全局周期非线性，破环面加法交换律的冷启动对称；
        * 奇数行 —— **包络原子**（ω ≡ 0，κ = kappa_init）：有界支撑内的局部门控；
        * 中心 —— 由脉冲表的随机线性组合 + 小噪声生成，覆盖真实可达区域（不浪费包络）。
        """
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        dim = self.dim
        layer = TorusWavepacketLayer(
            dim, num_oblique=self.num_oblique, eta=self.eta, ridge=self.ridge, device=str(self.device)
        )
        pulses_cpu = pulse_table.detach().to("cpu").to(torch.float64)
        carrier_dirs = [d for d in range(dim) if d not in (BUS_READY_DIM, BUS_DATA_DIM)]
        centers: List[torch.Tensor] = []
        omegas: List[torch.Tensor] = []
        kappas: List[torch.Tensor] = []
        for m in range(self.num_packets):
            k = int(torch.randint(1, 4, (1,), generator=gen).item())
            picks = torch.randint(0, int(alphabet_size), (k,), generator=gen)
            base = pulses_cpu[picks].sum(dim=0)
            noise = torch.randn(dim, generator=gen, dtype=torch.float64) * self.center_noise
            centers.append(base + noise)
            omega = torch.zeros(dim, dtype=torch.float64)
            kappa = torch.zeros(dim, dtype=torch.float64)
            if m % 2 == 0:
                # 纯载波：单轴整格频率（±1 或 ±2），保证 h → h + 256 严格周期
                axis = carrier_dirs[(m // 2) % max(1, len(carrier_dirs))]
                sign = 1.0 if (m // 2) % 2 == 0 else -1.0
                omega[axis] = sign * (1.0 + float((m // 4) % 2))
            else:
                kappa = torch.full((dim,), self.kappa_init, dtype=torch.float64)
            omegas.append(omega)
            kappas.append(kappa)
        for m in range(self.num_packets):
            layer.append_packet(
                center=centers[m],
                omega=omegas[m],
                kappa_axis=kappas[m],
                oblique_a=torch.zeros((self.num_oblique, dim), dtype=torch.float64),
                kappa_obl=torch.zeros((self.num_oblique,), dtype=torch.float64),
            )
        # 权重从 0 起步：F ≡ 0 是严格真空起点，梯度由引脚残差直接给出（零随机源）
        layer.weights = torch.zeros(
            (2 * layer.num_packets, dim), dtype=torch.float64, device=self.device
        )
        return layer

    # ------------------------------------------------------------------ 前向
    def _field(self, layer: TorusWavepacketLayer, h: torch.Tensor) -> torch.Tensor:
        return layer.forward(h)

    def _rollout(
        self,
        layer: TorusWavepacketLayer,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        pulse: torch.Tensor,
        out_syms: torch.Tensor,
        quantize: bool,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        多拍展开器：对 `S` 条等长序列一次性展开真机 4 拍算子并累计四项损失。

        `inputs / targets` 形状 [S, N]（`targets < 0` 表示该拍**不应输出**），`pulse` 为 [V, D]，
        `out_syms` 为全部可能被吐出的符号（引脚集合，由语料目标集合导出，零人工指定）。
        """
        step = _ste_round if quantize else (lambda t: t)
        dev = self.device
        num_symb, batch = int(pulse.shape[0]), int(inputs.shape[0])
        slots = int(inputs.shape[1])
        data_levels = torch.tensor(
            [sequence_data_value(s) for s in range(num_symb)], dtype=torch.float64, device=dev
        )
        pin_levels = data_levels[out_syms.to(torch.long)]
        h = torch.zeros((batch, self.dim), dtype=torch.float64, device=dev)
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        acc = {"pin": zero, "noemit": zero, "ready": zero, "still": zero, "still_max": zero}
        n_pin = n_noemit = 0
        # 初始 <listen> 真空（h ≡ 0）同样必须严格静止：空机器空 stdin 时零漂移
        f0 = self._field(layer, h)
        acc["still"] = acc["still"] + torch.clamp((f0 * f0).sum(dim=-1) - STILL_TOL_SQ, min=0.0).sum()
        acc["still_max"] = torch.maximum(acc["still_max"], (f0 * f0).sum(dim=-1).max())
        for k in range(slots):
            pulse_k = pulse[inputs[:, k]].to(torch.float64)
            # 拍 A：读拍（F(h_prev) ≈ 0 ⇒ 位移几乎全由硬件脉冲给出）
            s = wrap_torus(step(h + self._field(layer, h) + pulse_k))
            # 拍 B：转拍（<output> 引脚在此拍被几何命中）
            e = wrap_torus(step(s + self._field(layer, s)))
            # 拍 C：落拍（必须回到就绪线 dim0 = 0 / dim1 = 0）
            r = wrap_torus(step(e + self._field(layer, e)))
            e0, e1 = e[:, BUS_READY_DIM], e[:, BUS_DATA_DIM]
            emit = targets[:, k] >= 0
            if bool(emit.any()):
                want = data_levels[targets[emit, k].clamp(min=0)]
                acc["pin"] = acc["pin"] + (
                    circular_dist2(e0[emit]) + circular_dist2(e1[emit] - want)
                ).sum()
                n_pin += 2 * int(emit.sum().item())
            if bool((~emit).any()):
                idle0 = circular_dist2(e0[~emit])
                idle1 = e1[~emit]
                hinge = torch.zeros_like(idle0)
                for level in pin_levels:
                    hinge = hinge + torch.clamp(
                        self.noemit_margin ** 2 - (idle0 + circular_dist2(idle1 - level)), min=0.0
                    )
                acc["noemit"] = acc["noemit"] + hinge.sum()
                n_noemit += int((~emit).sum().item()) * int(pin_levels.numel())
            acc["ready"] = acc["ready"] + (
                circular_dist2(r[:, BUS_READY_DIM]) + circular_dist2(r[:, BUS_DATA_DIM])
            ).sum()
            f_r = self._field(layer, r)
            acc["still"] = acc["still"] + torch.clamp(
                (f_r * f_r).sum(dim=-1) - STILL_TOL_SQ, min=0.0
            ).sum()
            acc["still_max"] = torch.maximum(acc["still_max"], (f_r * f_r).sum(dim=-1).max())
            h = r
        acc["pin"] = acc["pin"] / max(1, n_pin)
        acc["noemit"] = acc["noemit"] / max(1, n_noemit)
        acc["ready"] = acc["ready"] / max(1, 2 * batch * slots)
        acc["still"] = acc["still"] / max(1, batch * (slots + 1))
        return h, acc

    # ------------------------------------------------------------------ 训练
    def fit(
        self,
        sequences: Sequence[Dict[str, object]],
        pulse_table: Optional[torch.Tensor] = None,
        alphabet_size: Optional[int] = None,
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        """
        训练入口：`sequences` = [{"inputs": [..], "targets": [sym | None, ..]}, ...]。

        语料先 `sorted(set(...))`（严格去重 + 字典序）⇒ 零频次、零语料顺序效应。
        返回 `(layer, audit)`；`layer` 可直接 `attach_base_field` 到真机。
        """
        started = time.time()
        canon = _canonicalize_sequences(sequences)
        if not canon:
            raise ValueError("空语料")
        length = len(canon[0][0])
        if any(len(row[0]) != length for row in canon):
            raise ValueError("同一任务内序列长度必须一致（拍数对齐的 UART 帧）")
        inputs = torch.tensor([row[0] for row in canon], dtype=torch.long, device=self.device)
        targets = torch.tensor([row[1] for row in canon], dtype=torch.long, device=self.device)
        num_symb = int(
            alphabet_size or (max(int(inputs.max().item()), int(targets.max().item())) + 1)
        )
        if pulse_table is None:
            pulse_table = build_sequence_pulse_table(num_symb, self.dim)
        pulse = pulse_table.to(torch.int64).to(self.device)
        if int(pulse.shape[0]) < num_symb:
            raise ValueError("脉冲表行数必须覆盖全部符号")
        # 输出引脚集合 = 语料里真实出现过的目标符号（零人工指定，严格由任务导出）
        out_syms = torch.unique(targets[targets >= 0].to(torch.long)).to(self.device)

        layer = self._init_layer(pulse, num_symb)
        # ω 在初始化时即为整格常数并**冻结**：环面周期性 h → h + 256z 从此零误差，
        # 结晶 `snap_to_torus_lattice` 不会把学好的场撕坏（ω 是几何常数，不是自由参数）。
        layer.omega.requires_grad_(False)
        layer.centers.requires_grad_(True)
        layer.kappa_axis.requires_grad_(True)
        layer.weights.requires_grad_(True)
        optimizer = torch.optim.Adam(
            [
                {"params": [layer.weights], "lr": self.weights_lr},
                {"params": [layer.centers, layer.kappa_axis], "lr": self.geometry_lr},
            ]
        )
        history: List[Dict[str, float]] = []
        total = self.steps_continuous + self.steps_quantized
        for step_idx in range(total):
            if step_idx == self.steps_continuous:
                # 切到 int8 直通量化：学习率整体降档，避免 STE 噪声把已收敛的场震散
                for group in optimizer.param_groups:
                    group["lr"] = float(group["lr"]) * self.ste_lr_scale
            quantize = step_idx >= self.steps_continuous
            # 静止约束采用**由松到紧的课程**：先让引脚/时序场成形（权重 ~1），
            # 再在前 60% 步数内线性升到硬约束权重，否则 F≡0 这个"处处静止"的平凡解
            # 会把整个场按死在真空里，引脚永远学不出来。
            ramp = min(1.0, (step_idx + 1) / max(1.0, 0.6 * total))
            still_w = self.still_weight * ramp
            optimizer.zero_grad()
            _, acc = self._rollout(layer, inputs, targets, pulse, out_syms, quantize)
            loss = (
                acc["pin"]
                + acc["noemit"]
                + self.ready_weight * acc["ready"]
                + still_w * acc["still"]
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                layer.kappa_axis.clamp_(min=0.0)
            if self.log_every and (step_idx % self.log_every == 0 or step_idx == total - 1):
                entry = {
                    "step": float(step_idx),
                    "loss": float(loss.item()),
                    "pin": float(acc["pin"].item()),
                    "noemit": float(acc["noemit"].item()),
                    "ready": float(acc["ready"].item()),
                    "still": float(acc["still"].item()),
                }
                history.append(entry)
                if self.verbose:
                    print(
                        "[seq-trainer] step={:5d} loss={:.4f} pin={:.4f} noemit={:.4f} "
                        "ready={:.4f} still={:.4f}{}".format(
                            step_idx,
                            entry["loss"],
                            entry["pin"],
                            entry["noemit"],
                            entry["ready"],
                            entry["still"],
                            " [int8-STE]" if quantize else "",
                        ),
                        flush=True,
                    )
        with torch.no_grad():
            layer.snap_to_torus_lattice()
            layer.strip_training_ledger()
            _, acc_final = self._rollout(layer, inputs, targets, pulse, out_syms, quantize=True)
            max_ready_field_norm = float(torch.sqrt(acc_final["still_max"]).item())
        final = self.simulate_corpus(layer, canon, pulse_table, out_syms)
        audit: Dict[str, object] = {
            "num_sequences": len(canon),
            "length": int(length),
            "alphabet_size": num_symb,
            "num_packets": int(layer.num_packets),
            "steps": {"continuous": self.steps_continuous, "quantized": self.steps_quantized},
            "loss_history": history,
            "train_slot_accuracy": final["slot_accuracy"],
            "train_exact_sequences": final["exact_sequences"],
            "train_emitted": final["emitted"],
            "max_ready_field_norm": round(max_ready_field_norm, 4),
            "wfi_exact": bool(max_ready_field_norm < 0.5),
            "omega_integer_ratio": float(
                (layer.omega == torch.round(layer.omega)).to(torch.float64).mean().item()
            )
            if layer.num_packets
            else 1.0,
            "wall_seconds": round(time.time() - started, 3),
        }
        return layer, audit

    # ------------------------------------------------------------------ 真机预演
    def simulate_corpus(
        self,
        layer: TorusWavepacketLayer,
        canon: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
        pulse_table: torch.Tensor,
        out_syms: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """在 int8 环面上逐拍预演（与真机 `tick()` 同口径），返回逐序列吐字节结果。"""
        if out_syms is None:
            flat = [t for _, tg in canon for t in tg if t >= 0]
            out_syms = torch.tensor(sorted(set(flat)), dtype=torch.long)
        emitted_rows: List[List[int]] = []
        exact = 0
        hit = 0
        total = 0
        for ins, tgts in canon:
            got = self.simulate_sequence(layer, ins, pulse_table, out_syms)
            emitted_rows.append(got)
            want = [int(t) for t in tgts if int(t) >= 0]
            exact += int(got == want)
            hit += sum(1 for k in range(min(len(got), len(want))) if got[k] == want[k])
            total += len(want)
        return {
            "emitted": emitted_rows,
            "exact_sequences": int(exact),
            "slot_accuracy": round(hit / total, 6) if total else 1.0,
        }

    def simulate_sequence(
        self,
        layer: TorusWavepacketLayer,
        inputs: Sequence[int],
        pulse_table: torch.Tensor,
        out_syms: Optional[torch.Tensor] = None,
    ) -> List[int]:
        """
        单条序列的 int8 逐拍预演：返回**实际**吐出的符号列表（含乱码，绝不修正）。

        逐拍口径与 `PenroseV2Machine.tick()` 严格一致：先做引脚几何判定（本拍输出/静默），
        再执行 `h ← h ⊕ round(F(h) (+ 脉冲))`；因此这里的结果与真机逐 bit 可对账。
        """
        levels = sorted(int(s) for s in out_syms.tolist()) if out_syms is not None else []
        h = torch.zeros(self.dim, dtype=torch.int8, device=self.device)
        zero = torch.zeros(1, dtype=torch.int8, device=self.device)
        out: List[int] = []

        def pin_event(state: torch.Tensor) -> Optional[int]:
            """
            与真机 `PinTable.query_top1` **逐条同口径**的引脚判定：

            候选顺序 = [全部 <output>（按符号升序）, <listen>]；取**最小掩码距离**，
            并列时取下标较小者（因此"吐字节"优先于"听"）；超过靶心半径则无事件。
            `<output>` 掩码 = {dim0, dim1}，靶心 = (0, data_level(sym))；
            `<listen>` 掩码 = {dim0, dim1}，靶心 = (0, 0)（总线整体静默）。
            """
            e0 = int(torus_diff(state[BUS_READY_DIM : BUS_READY_DIM + 1], zero)[0].item())
            e1 = int(torus_diff(state[BUS_DATA_DIM : BUS_DATA_DIM + 1], zero)[0].item())
            dists: List[float] = []
            for sym in levels:
                level = sequence_data_value(sym)
                dv = int(
                    torus_diff(
                        state[BUS_DATA_DIM : BUS_DATA_DIM + 1],
                        torch.tensor([level], dtype=torch.int8, device=self.device),
                    )[0].item()
                )
                dists.append(float(e0 * e0 + dv * dv))
            dists.append(float(e0 * e0 + e1 * e1))  # <listen>
            best_idx = 0
            best = dists[0]
            for j in range(1, len(dists)):
                if dists[j] < best:
                    best, best_idx = dists[j], j
            if best > float(self.pin_radius) ** 2:
                return None
            return int(levels[best_idx]) if best_idx < len(levels) else None

        def advance(state: torch.Tensor) -> torch.Tensor:
            delta = clamp_v_int8(self._field(layer, state.unsqueeze(0))[0])
            return torus_add(state, delta)

        for x in inputs:
            hit_sym = pin_event(h)  # 拍 A：读拍前的引脚判定（只可能是 <listen>）
            if hit_sym is not None:
                out.append(hit_sym)
            h = torus_add(advance(h), pulse_table[x].to(torch.int8))
            hit_sym = pin_event(h)  # 拍 B：<output> 唯一合法触发点
            if hit_sym is not None:
                out.append(hit_sym)
            h = advance(h)  # 拍 C：落拍
            hit_sym = pin_event(h)
            if hit_sym is not None:
                out.append(hit_sym)
            h = advance(h)  # 拍 D：下一字节的读拍前静止状态
        return out


def _canonicalize_sequences(
    sequences: Sequence[Dict[str, object]],
) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """严格去重 + 字典序排序：打乱 / 任意次复制都不改变训练结果（零频次、零顺序效应）。"""
    seen = set()
    rows: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    for item in sequences:
        ins = tuple(int(x) for x in item["inputs"])  # type: ignore[index]
        tg = tuple(-1 if t is None else int(t) for t in item["targets"])  # type: ignore[index]
        if len(ins) != len(tg):
            raise ValueError("inputs 与 targets 长度必须一致（逐拍对齐的 UART 帧）")
        key = (ins, tg)
        if key in seen:
            continue
        seen.add(key)
        rows.append(key)
    rows.sort()
    return rows
