#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2.3 支柱 7 —— 纯 `stdin` 时序波包训练器（SequenceWavepacketTrainer）
=============================================================================
Gap 1（原始字节流 → 内在轨迹 → 波包训练 → 自回归生成）与 Gap 2（多峰歧义
由上下文流形微扰分叉）的**唯一**训练入口。

零 Trie / 零手画中间坐标（用户第一性原理铁律）
----------------------------------------------
时序 100% 由 `stdin` 先进先出的读取顺序驱动：同一台 `PenroseV2Machine`、同一个
波包矢量场 `F_θ(h)`，只是被「多拍展开」地反复求值。中间状态 `s_k / e_k / r_k`
**全部由场自己长出来**，脚本一个坐标都不画。

硬件总线协议（真实 UART 忙标志）
--------------------------------
    `dim 0` —— 总线忙线 RX_BUSY：任何输入字节脉冲都把它举到 `BUSY_LEVEL = +64`；
    `dim 1` —— 数据字节线：`0` = 无输出，`sequence_data_value(y)` = 吐出符号 y；
    `dim 2..D-1` —— **完全自由的记忆维**（引脚掩码全 False，记什么由动力学决定）。

忙标志是**纯硬件电平**：对所有输入符号完全相同，不含任何任务语义。它唯一的作用是
把一拍之内必然先后发生的三件事在几何上彻底分开，从而让原生 `IDLE_WFI` 自洽：

    就绪态 r = (0, 0, mem)         → <listen> 命中；F(r) ≡ 0（结构性真空 ⇒ 零停顿漂移）
    计算态 s = (+64, 0, mem)       → 距 <listen> 与 <output> 均 ≥ 64 > 引脚半径
    发射态 e = (0, level(y), mem)  → <output:y> 唯一命中（同一拍内被场推回就绪态）

一个字节的拍数与真机 `tick()` 逐拍同口径：
    读拍 r→s（吞字节）、计算拍 s→e（或 s→r 静默）、发射拍 e→r'（仅应输出拍）、
    最后一拍在 r' 上「命中 <listen> ∧ 位移严格为 0」⇒ 引擎自动 `IDLE_WFI`。

三区严格代数正交（`_init_layer`）
---------------------------------
    * 存在波包      —— κ ≡ 0、ω ≡ 0 ⇒ E ≡ 1：`has_hit` 恒为真（永不 VACUUM_RESET），
                       且其权重行恒被钉死为 0 ⇒ 对 Δ 的贡献恒为 0；
    * 计算波包群    —— 只在 `dim0 ≈ +64` 有支撑（`κ₀ = 8`，其余维 `κ ≡ 0`）；
    * 归位波包群    —— 只在 `dim0 ≈ 0 ∧ dim1 ≈ level(y)` 有支撑（`κ₀ = 8, κ₁ = 12`）。

门控在「非激活区」满足 `exp(-κ·sin²(π·Δ/256)) < η`，因此
`F(任意就绪态) ≡ 0` 是**几何定律**而非被训练出来的记忆：空 `stdin` 停顿拍零漂移
与 `h → h + 256z` 严格周期同时成立，且与记忆里存了什么完全无关。

自由记忆维**全程纯波态**（`κ_{2..D-1} ≡ 0`）：全局支撑、处处有梯度、零死神经元、
零针尖 RBF 死记硬背。泛化归纳偏置来自 `ω` 整格载波本身（含 Hadamard 共振频率
`ω = 2`：±32 的脉冲和恰好落在 ±64 的整格节点上，`a == b` 在整格上可判别）。

训练目标（全可微 · 零激活函数 · 零频次/零顺序效应）
----------------------------------------------------
    L = L_pin + L_noemit + ready_weight · L_ready + still_weight · L_still
    * L_pin    : 应输出拍的 `e_k` 必须落在该符号的 <output> 引脚靶心（环面 sin² 距离）；
    * L_noemit : 不应输出拍的 `e_k` 必须远离**全部**输出引脚（hinge 推斥，零乱码）；
    * L_ready  : 每个 `r_k` 必须回到就绪线（`dim0 = 0, dim1 = 0`），口径 `Σ/(2·batch·slots)`。
                  **不可**改成 `0.5·(mean + max)`：最坏槽的回拉系数会被放大 18 倍（`5/36 → 2.5`），
                  把 `e₁` 永久锁死在归位波包的 η 真空区（`dim1 ∈ [-5.33, +5.33]`），
                  实测 T1 `6/6 → 0/6`、`frames_ok 6 → 0`（`report_c.md` §1.2）；
    * L_still  : 就绪态必须**结构静止**（`round(F(r_k)) ≡ 0` 全维），否则引擎永不 `IDLE_WFI`。
                 用 int8 对齐的死区 hinge `Σ_d max(|F_d| - 0.5, 0)²`：一旦取整已为 0 就**停止施压**，
                 不会像 L2 那样把整个场按扁（`学术发现.md` 发现 66 的反面教训）。

读拍口径 + 硬件总线复位初值（v2.2.4 定案，`学术发现.md` 发现 67）
------------------------------------------------------------------
真机只有在 `h` 命中 `<listen>` 且 `round(F(h)) ≡ 0` 时才会 `pop_rx` 并注入脉冲。因此训练侧的
读拍**只允许**是「就绪态 + 纯硬件脉冲」：`s = h ⊕ round(e(x_k))`，绝不把 `F(r_{k-1})` 掺进来。
旧口径 `s = h ⊕ round(F(h) + e(x_k))` 允许场在「`r_{k-1}` 并未回到就绪线」时**白嫖一层额外计算**，
于是优化器会收敛到「`slot k` 的上一个归位拍停在中途、靠下一拍的 `F(r)` 把它弹回来」这种
在 `_rollout` 里合法、但在真机上永久死锁的非物理解（实测：T3 真机 0/3、B4 全语料的 `m=0`
半区 16/16 全部卡死在 `slot 0`，见 `workspace/experiment_log/v2_stage7_probe/`）。

但只删 `F(h)` 是不够的（G1：T1 `6/6 → 3/6`）—— 因为**零初始化把轨线生在 η 真空里**：
`step 0` 时 `s_k` 逐槽落在 `dim0 = +64, +128, -64`，后两者落在计算波包支撑区
`(10.34, 117.66)` 之外 ⇒ `slot 1/2` 零梯度。真正的修法是 `_init_layer` 里的
**硬件总线复位初值**：把 `dim0 = -BUSY_LEVEL` 与 `dim1 = -level(y)` 写进 `ω ≡ 0` 常数波包，
使 `F(就绪态) ≡ 0`、`F(忙态) = (-64, 0)`、`F(发射态) = (0, -level(y))` 在 `step 0` 就精确成立。
实测（`report_c.md` §3）：同一套 `1600+400` 步下 T1 `6/6`、T3 `3/3`（零死锁）、
B4 全语料 `32/32`、自审与真机逐条一致；而不加该初值的 G3 只有 `4/6 / 2/3 / 31/32`。

可训练参数只有闭式谱载荷 `weights`：中心 / κ / ω 全部是硬件常量并冻结，故训练是
「固定非线性特征 + 线性读出 + 多拍展开」的凸问题——处处有梯度、无死神经元、
无几何崩塌，且 `Adam + 余弦退火 + 梯度裁剪` 足以稳定收敛。

语料先做 `sorted(set(...))` 去重排序 ⇒ 打乱顺序、任意序列复制 100 遍，参数逐 bit 一致。
收口：`snap_to_torus_lattice()` 格点结晶 → 交付**原生** `TorusWavepacketLayer`，
经 `ModularField` 适配器挂到 `PenroseV2Machine.attach_base_field(...)`（无需任何新引擎特性）：
环面步长的 int8 量化唯一由引擎的 `torus_add`（模 256 群加法）执行，训练口径与真机口径逐 bit 同一。
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .torus_math import make_hadamard_pulses, torus_add, torus_diff
from .wavepacket_layer import TorusWavepacketLayer

MOD = 256.0
PI_OVER_MOD = math.pi / 256.0
_CHORD_SCALE = MOD / math.pi  # sin(πΔ/256) → 坐标单位的环面弦距

BUS_READY_DIM = 0  # <listen>/总线忙线（RX_BUSY）
BUS_DATA_DIM = 1  # 数据字节线
BUSY_LEVEL = 64  # 硬件忙标志电平（对所有输入符号完全一致，零任务语义）
DATA_LEVEL_BASE = 48  # 输出符号电平幅度基数（最小 |level| 距空闲电平 48）
DATA_LEVEL_STEP = 48  # 相邻输出符号电平间距（≥ 4.8× 引脚半径，零串扰）
BUS_GATE_KAPPA = 8.0  # 忙线门控：dim0 = 0 处 exp(-4.0) = 0.018 < η ⇒ 严格真空
DATA_GATE_KAPPA = 12.0  # 数据线门控：dim1 = 0 处 exp(-3.70) = 0.025 < η ⇒ 严格真空
STILL_DEAD_ZONE = 0.5  # int8 死区：|F_d| < 0.5 ⇒ round 必为 0 ⇒ 该维已结构性静止



def wrap_torus(x: torch.Tensor) -> torch.Tensor:
    """把连续坐标卷回环面基本域 [0, 256)。"""
    return torch.remainder(x, MOD)


def circular_dist2(delta: torch.Tensor) -> torch.Tensor:
    """256 周期光滑距离平方（坐标单位）；零激活函数：`sin²` 的乘法平方。"""
    return (torch.sin(PI_OVER_MOD * delta) * _CHORD_SCALE) ** 2


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    """直通式量化：前向严格落在 int8 格点，反向恒等梯度（零激活函数）。"""
    return x + (torch.round(x) - x).detach()


class ModularField:
    """
    把「int8 步长量化」的唯一权柄交还给引擎的环面群加法（v2.2.3 修法 A）。

    为什么必须先有这个声明
    ----------------------
    `h ∈ Z_256^D` 是**模 256 群**：一步位移的合法整数代表元有无穷多个
    （`+192 ≡ −64 (mod 256)`）。而 `TorusWavepacketLayer.field_step(quantize_v=True)`
    历史上做的是 `clamp(round(Δ), ±127)`——**截断不是群同态**：它把 `+191.8`（≡ −64）
    折成 `+127`（≠ −64）。训练器侧 `_ste_round` + `torus_add` 严格模 256，
    于是两边从第二拍起分道扬镳（实测：训练侧 6/6 全对，真机侧 0/6、56 拍永不 `IDLE_WFI`，
    存档见 `workspace/experiment_log/v2_stage7/probe_modular_clamp_divergence.py`）。

    本适配器只声明一件事：后端只输出**实数** Δh，量化与卷绕一律由
    `PenroseV2Machine.tick()` 的 `torch.round` + `torus_add` 完成：

        Δh_real  --round-->  Z  --(mod 256)-->  h'

    零参数、零状态、零任务语义（不含任何频次 / 顺序 / 目标符号信息），
    纯粹是几何口径声明，因此训练口径与真机口径逐 bit 同一。

    用法：`machine.attach_base_field(ModularField(layer))`；
    会话覆盖层同理 `machine.attach_ctx_field(ModularField(ctx_layer))`。
    """

    def __init__(self, layer: TorusWavepacketLayer) -> None:
        self.layer = layer

    def field_step(
        self, h: torch.Tensor, quantize_v: bool = True, eta: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """透传内层 `field_step`，但强制实数口径（量化交给引擎的模 256 加法）。"""
        return self.layer.field_step(h, quantize_v=False, eta=eta)

    # -- 只读代理：让上层（审计 / 存盘 / 报告）仍能看见内层波包层的结构 ---------
    def __getattr__(self, name: str):
        if name == "layer":  # 防止 `__init__` 之前的递归自引用
            raise AttributeError(name)
        return getattr(self.layer, name)

    def to_dict(self, include_ledger: bool = True) -> Dict[str, object]:
        """整机存盘落到**内层波包层**（适配器本身无参数）：重新加载得到原生层。"""
        return self.layer.to_dict(include_ledger=include_ledger)


def sequence_data_value(symbol: int) -> int:
    """
    数据线电平编码：符号 → `dim 1` 上的电平。

    取对称双极排布 `{+48, -48, +96, -96}`（相邻电平环面间距 ≥ 48 > 4.8× 引脚半径 10），
    最小绝对值 48 使「空闲电平 0」与任何输出电平的环面距离 ≥ 48，归位波包在
    `dim1 = 0` 处严格落入 η 真空（零串扰）。
    """
    magnitude = DATA_LEVEL_BASE + DATA_LEVEL_STEP * (int(symbol) // 2)
    sign = 1 if int(symbol) % 2 == 0 else -1
    value = int(sign * magnitude)
    if not -127 <= value <= 127:
        raise ValueError("输出符号数超出 int8 数据线可编码范围（最多 4 个符号）")
    return value


def build_sequence_pulse_table(
    alphabet_size: int,
    dim: int,
    amplitude: int = 32,
    busy_level: int = BUSY_LEVEL,
    bus_dims: Tuple[int, ...] = (BUS_READY_DIM, BUS_DATA_DIM),
) -> torch.Tensor:
    """
    输入脉冲表 `e(c)`（硬件常量，零任务语义）。

    * `dim 0` 统一举到硬件忙标志 `busy_level`（所有符号完全相同，零任务信息）；
    * `dim 1` 恒 0（数据线永远只由波包场自己写，"输出选通"不可能被输入脉冲伪造）；
    * `dim 2..D-1` 取 Sylvester Hadamard 正交行（幅值 `amplitude`），不同符号互不混淆。
    """
    table = make_hadamard_pulses(int(alphabet_size), int(dim), amplitude=int(amplitude)).clone()
    table[:, int(bus_dims[0])] = int(busy_level)
    table[:, int(bus_dims[1])] = 0
    return table


def carrier_vectors(dim: int, count: int) -> List[torch.Tensor]:
    """
    确定性整格波矢表（零随机源、零语料统计、零频次）。

    铺法顺序即泛化优先级：
      0 号          —— ω ≡ 0 常数项（唯一不随记忆坐标变化的特征）；
      `ω = ±2·e_d`  —— **Hadamard 共振**：±32 的脉冲和在整格上恰落在 ±64 节点，
                      `cos(π·h_d/64)` / `sin(π·h_d/64)` 在 ±32 网格上取极值；
      `ω = ±1·e_d`  —— 低频载波，供记忆维做整格路由；
      `2e_i ± 2e_j` —— 两维交叉共振，供跨维交互（相等 / 异或一类高阶关系）使用。
    全部为整数 ⇒ `h → h + 256z` 严格周期（零结晶误差）。
    """
    dim = int(dim)
    free = [d for d in range(dim) if d not in (BUS_READY_DIM, BUS_DATA_DIM)]
    plans: List[torch.Tensor] = [torch.zeros(dim, dtype=torch.float64)]
    if int(count) <= 1:
        return plans[: int(count)]
    for frequency in (2.0, 1.0):
        for axis in free:
            for sign in (1.0, -1.0):
                if len(plans) >= int(count):
                    return plans[: int(count)]
                vec = torch.zeros(dim, dtype=torch.float64)
                vec[axis] = sign * frequency
                plans.append(vec)
    for i, left in enumerate(free):
        for right in free[i + 1 :]:
            for sign in (1.0, -1.0):
                if len(plans) >= int(count):
                    return plans[: int(count)]
                vec = torch.zeros(dim, dtype=torch.float64)
                vec[left] = 2.0
                vec[right] = sign * 2.0
                plans.append(vec)
    return plans[: int(count)]


class SequenceWavepacketTrainer:
    """
    纯 `stdin` 时序波包训练器：唯一产物是一个**原生** `TorusWavepacketLayer`。

    训练方式：把真机逐拍算子（读拍 → 计算拍 → 可选归位拍 → `IDLE_WFI`）在连续环面上
    **多拍展开**，用 Adam 直接雕塑闭式谱载荷 `weights`（几何全部冻结为硬件常量），
    末段切到 int8 直通量化（前向与真机逐 bit 一致），最后 `snap_to_torus_lattice()` 结晶。

    零频次 / 零顺序：语料先经 `_canonicalize_sequences` 去重 + 字典序排序，
    因此倒序、任意次复制都不改变任何一位参数。
    """

    def __init__(
        self,
        dim: int = 16,
        num_compute: int = 64,
        num_emit: int = 16,
        num_oblique: int = 0,
        eta: float = 0.05,
        ridge: float = 1e-6,
        seed: int = 0,
        device: str = "cpu",
        weights_lr: float = 0.12,
        steps_continuous: int = 900,
        steps_quantized: int = 300,
        pin_radius: float = 10.0,
        noemit_margin: float = 12.0,
        ready_weight: float = 5.0,
        still_weight: float = 10.0,
        ste_lr_scale: float = 0.2,
        grad_clip: float = 5.0,
        log_every: int = 0,
        verbose: bool = False,
    ) -> None:
        if int(dim) < 3:
            raise ValueError("dim 必须 >= 3（dim0/dim1 为硬件总线，其余为自由记忆维）")
        self.dim = int(dim)
        self.num_compute = int(max(1, num_compute))
        self.num_emit = int(max(1, num_emit))
        self.num_oblique = int(max(0, num_oblique))
        self.eta = float(eta)
        self.ridge = float(ridge)
        self.seed = int(seed)  # 保留以维持 API 稳定：几何完全确定性，无随机源
        self.device = torch.device(device)
        self.weights_lr = float(weights_lr)
        self.steps_continuous = int(steps_continuous)
        self.steps_quantized = int(steps_quantized)
        self.pin_radius = float(pin_radius)
        self.noemit_margin = float(noemit_margin)
        self.ready_weight = float(ready_weight)
        self.still_weight = float(still_weight)
        self.ste_lr_scale = float(ste_lr_scale)
        self.grad_clip = float(grad_clip)
        self.log_every = int(log_every)
        self.verbose = bool(verbose)

    # ------------------------------------------------------------------ 结构
    def _free_dims(self) -> List[int]:
        return [d for d in range(self.dim) if d not in (BUS_READY_DIM, BUS_DATA_DIM)]

    def _blank_oblique(self) -> torch.Tensor:
        return torch.zeros((self.num_oblique, self.dim), dtype=torch.float64)

    def _init_layer(self, out_syms: Sequence[int]) -> Tuple[TorusWavepacketLayer, torch.Tensor]:
        """
        确定性三区门控初始化（只读硬件常数，零语料统计、零随机源）：

        * 存在波包（1 颗，行 0）—— 中心 0、κ ≡ 0、ω ≡ 0 ⇒ E ≡ 1，且权重行被钉死为 0：
          `has_hit` 恒为真（永不 VACUUM_RESET），同时对 Δ 的贡献恒为 0；
        * 计算波包群（`num_compute` 颗）—— 只在 `dim0 ≈ BUSY_LEVEL` 睁开；
        * 归位波包群（每个输出符号 `num_emit` 颗）—— 只在 `dim0 ≈ 0 ∧ dim1 ≈ level(y)` 睁开。

        三区在自由记忆维上 `κ ≡ 0`（纯波态）。返回 `(layer, weight_gate)`，
        `weight_gate` 为乘性掩码：存在波包的两行恒 0（结构性常数，训练中每步回钳）。
        """
        dim = self.dim
        layer = TorusWavepacketLayer(
            dim,
            num_oblique=self.num_oblique,
            eta=self.eta,
            ridge=self.ridge,
            device=str(self.device),
        )
        zero_vec = torch.zeros(dim, dtype=torch.float64)
        empty_obl = torch.zeros((self.num_oblique,), dtype=torch.float64)
        # ---- 存在波包：全局 E ≡ 1，权重恒 0 -------------------------------------
        layer.append_packet(
            center=zero_vec.clone(),
            omega=zero_vec.clone(),
            kappa_axis=zero_vec.clone(),
            oblique_a=self._blank_oblique(),
            kappa_obl=empty_obl.clone(),
        )
        # ---- 计算波包群：只在忙线被举起（dim0 = BUSY_LEVEL）时睁开 --------------
        compute_kappa = zero_vec.clone()
        compute_kappa[BUS_READY_DIM] = BUS_GATE_KAPPA
        compute_center = zero_vec.clone()
        compute_center[BUS_READY_DIM] = float(BUSY_LEVEL)
        for plan in carrier_vectors(dim, self.num_compute):
            layer.append_packet(
                center=compute_center.clone(),
                omega=plan,
                kappa_axis=compute_kappa.clone(),
                oblique_a=self._blank_oblique(),
                kappa_obl=empty_obl.clone(),
            )
        # ---- 归位波包群：只在发射态（dim0 = 0 ∧ dim1 = level(y)）睁开 -----------
        emit_kappa = zero_vec.clone()
        emit_kappa[BUS_READY_DIM] = BUS_GATE_KAPPA
        emit_kappa[BUS_DATA_DIM] = DATA_GATE_KAPPA
        emit_syms = sorted(int(s) for s in out_syms)
        for sym in emit_syms:
            emit_center = zero_vec.clone()
            emit_center[BUS_DATA_DIM] = float(sequence_data_value(sym))
            for plan in carrier_vectors(dim, self.num_emit):
                layer.append_packet(
                    center=emit_center.clone(),
                    omega=plan,
                    kappa_axis=emit_kappa.clone(),
                    oblique_a=self._blank_oblique(),
                    kappa_obl=empty_obl.clone(),
                )
        num_packets = layer.num_packets
        layer.weights = torch.zeros(
            (2 * num_packets, dim), dtype=torch.float64, device=self.device
        )
        weight_gate = torch.ones((2 * num_packets, 1), dtype=torch.float64, device=self.device)
        weight_gate[0] = 0.0  # cos 通道：存在波包
        weight_gate[num_packets] = 0.0  # sin 通道：存在波包
        # ---- 硬件总线复位初值（v2.2.4）：三行硬件常数写进 ω≡0 常数波包 --------------
        # 只写「计算区 dim0 = -BUSY_LEVEL」与「归位区 dim1 = -level(y)」两类行，
        # 全部来自硬件总线常量（忙线电平 / 数据线电平编码），零任务语义、零频次、零顺序。
        # 因为包络在 η 真空外严格为 0（`exp(-q) < η ⇒ env ≡ 0`），这三行只在本区中心生效：
        #     F(就绪态 (0,0,mem))        ≡ 0                    ⇒ 就绪线是严格不动点
        #     F(忙态   (+64,0,mem))      = (-64, 0)             ⇒ 一拍拍回就绪线
        #     F(发射态 (0,level(y),mem)) = (0, -level(y))       ⇒ 一拍归位到数据线 0
        # 于是 `step 0` 起机器就出生在「读拍→计算拍→就绪线」的硬件不动点上：后续训练只需
        # 雕塑 `dim1` 的数据写入，不必再靠 `F(h)` 白嫖复位、也不会把槽生在 η 真空里。
        # 实证：`workspace/experiment_log/v2_stage7_fix1/report_c.md`（C2 vs C1 vs G3）。
        with torch.no_grad():
            omega_zero = layer.omega.abs().sum(dim=-1) == 0.0
            for idx in range(int(num_packets)):
                if not bool(omega_zero[idx]):
                    continue
                center = layer.centers[idx]
                busy = float(center[BUS_READY_DIM])
                data = float(center[BUS_DATA_DIM])
                if abs(busy - float(BUSY_LEVEL)) < 1e-9 and abs(data) < 1e-9:
                    layer.weights[idx, BUS_READY_DIM] = -float(BUSY_LEVEL)
                    continue
                if abs(busy) < 1e-9 and any(
                    abs(data - float(sequence_data_value(sym))) < 1e-9 for sym in emit_syms
                ):
                    layer.weights[idx, BUS_DATA_DIM] = -data
        return layer, weight_gate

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
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        多拍展开器：对 `S` 条等长序列一次性展开真机逐拍算子并累计三项损失。

        逐拍与真实 `PenroseV2Machine.tick()` 严格同口径（一字节 = 读拍 + 计算拍 +
        可选归位拍，随后一拍在就绪态判定 `IDLE_WFI`）：

            读拍（**必须**已在 <listen> 不动点上）：s = h ⊕ round(e(x_k))
            计算拍                                ：e = s ⊕ round(F(s))  ← <output> 唯一合法触发点
            归位拍（仅应输出拍）                   ：r = e ⊕ round(F(e))  ← 回到 (0, 0) 就绪线

        读拍**不含** `F(h)`：真机只有「命中 `<listen>` ∧ 位移为 0」才 `pop_rx`，因此读拍前的
        `r_{k-1}` 必须是严格不动点。若把 `F(h)` 掺进读拍，场就能在尚未归位时白嫖一层额外
        计算，从而收敛到真机上永久死锁的非物理解（见模块 docstring 的「读拍口径」）。

        `inputs / targets` 形状 [S, N]（`targets < 0` 表示该拍**不应输出**），
        `pulse` 为 [V, D]，`out_syms` 为全部可能被吐出的符号（引脚集合，由语料目标集合导出）。
        """
        step = _ste_round if quantize else (lambda t: t)
        dev = self.device
        num_symb = int(pulse.shape[0])
        batch = int(inputs.shape[0])
        slots = int(inputs.shape[1])
        data_levels = torch.zeros((num_symb,), dtype=torch.float64, device=dev)
        for sym in out_syms.tolist():
            data_levels[int(sym)] = float(sequence_data_value(int(sym)))
        pin_levels = data_levels[out_syms.to(torch.long)]
        h = torch.zeros((batch, self.dim), dtype=torch.float64, device=dev)
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        acc: Dict[str, torch.Tensor] = {
            "pin": zero,
            "noemit": zero,
            "ready": zero,
            "ready_max": zero,
            "still": zero,
            "still_max": zero,
            "ready_step_max": zero,
        }
        n_pin = 0
        n_noemit = 0

        def still_hinge(field: torch.Tensor) -> torch.Tensor:
            """
            int8 对齐的结构静止罚项（逐状态）：`Σ_d max(|F_d| - 0.5, 0)²`。

            真机 `IDLE_WFI` 的判据是 `round(F(r)).abs().max() == 0`（全维），等价于
            `|F_d| < 0.5 ∀d`。因此这里只在**越过死区之后**施压：一旦取整已为 0 就零梯度，
            不会像 L2 那样无差别把整个场按扁（发现 66：`weight_decay` 式的全局收缩
            会把必要的 `dim0` 复位步长一起压掉）。
            """
            excess = torch.clamp(field.abs() - STILL_DEAD_ZONE, min=0.0)
            return (excess * excess).sum(dim=-1)

        # 初始就绪态（h ≡ 0）同样必须严格静止：空机器空 stdin 时零漂移（结构性真空）
        f0 = self._field(layer, h)
        acc["still"] = acc["still"] + still_hinge(f0).mean()
        acc["still_max"] = torch.maximum(acc["still_max"], (f0 * f0).sum(dim=-1).max())
        acc["ready_step_max"] = torch.maximum(acc["ready_step_max"], torch.round(f0).abs().max())
        for k in range(slots):
            pulse_k = pulse[inputs[:, k]].to(torch.float64)
            # 拍 A：读拍 —— 就绪态 + 纯硬件脉冲（真机 pop_rx 的前提是 r_{k-1} 已严格静止）
            s = wrap_torus(step(h + pulse_k))
            # 拍 B：计算拍（<output> 引脚在此拍被几何命中）
            e = wrap_torus(step(s + self._field(layer, s)))
            emit = targets[:, k] >= 0
            # 拍 C：归位拍（只有真正吐字节的拍才有第三次跳转，与真机 tick 数严格一致）
            r_emit = wrap_torus(step(e + self._field(layer, e)))
            r = torch.where(emit.unsqueeze(-1), r_emit, e)
            e0, e1 = e[:, BUS_READY_DIM], e[:, BUS_DATA_DIM]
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
                        self.noemit_margin ** 2
                        - (idle0 + circular_dist2(idle1 - level)),
                        min=0.0,
                    )
                acc["noemit"] = acc["noemit"] + hinge.sum()
                n_noemit += int((~emit).sum().item()) * int(pin_levels.numel())
            ready_gap = (
                circular_dist2(r[:, BUS_READY_DIM]) + circular_dist2(r[:, BUS_DATA_DIM])
            )
            acc["ready"] = acc["ready"] + ready_gap.sum()
            # 最坏槽必须被兜住：真机只要一个 r_k 脱靶，该字节就吞不进去 ⇒ 整条序列死锁
            acc["ready_max"] = torch.maximum(acc["ready_max"], ready_gap.max())
            f_r = self._field(layer, r)
            acc["still"] = acc["still"] + still_hinge(f_r).mean()
            acc["still_max"] = torch.maximum(acc["still_max"], (f_r * f_r).sum(dim=-1).max())
            acc["ready_step_max"] = torch.maximum(
                acc["ready_step_max"], torch.round(f_r).abs().max()
            )
            h = r
        acc["pin"] = acc["pin"] / max(1, n_pin)
        acc["noemit"] = acc["noemit"] / max(1, n_noemit)
        # 旧口径（v2.2.3）恢复：分母 `2·batch·slots`，最坏槽不额外加权。
        # 依据（`workspace/experiment_log/v2_stage7_fix1/report_c.md` §1.2）：
        # `0.5·(mean + max)` 把最坏发射槽的 `ready` 回拉系数从 `5/36 = 0.139`
        # 放大到 `5 × 0.5 = 2.5`（18 倍），超过 `L_pin` 的 `~1/12`，把 `e₁` 永久锁死在
        # 归位波包的 η 真空区（`dim1 ∈ [-5.33, +5.33]`）—— 实测 T1 `6/6 → 0/6`、
        # `frames_ok 6 → 0`（G2/G4）。`ready_max` 仅作为日志量保留，不参与损失。
        acc["ready"] = acc["ready"] / max(1, 2 * batch * slots)
        acc["still"] = acc["still"] / max(1, slots + 1)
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

        layer, weight_gate = self._init_layer(out_syms)
        # 几何（中心 / κ / ω）全部是硬件常量：只有闭式谱载荷 `weights` 参与训练。
        for frozen in (layer.centers, layer.omega, layer.kappa_axis, layer.oblique_a, layer.kappa_obl):
            frozen.requires_grad_(False)
        layer.weights.requires_grad_(True)
        optimizer = torch.optim.Adam([layer.weights], lr=self.weights_lr)

        history: List[Dict[str, float]] = []
        total = self.steps_continuous + self.steps_quantized
        for step_idx in range(total):
            quantize = step_idx >= self.steps_continuous
            progress = float(step_idx + 1) / float(max(1, total))
            base_lr = self.weights_lr * (self.ste_lr_scale if quantize else 1.0)
            # 余弦退火：连续段从 lr 平滑降到 5%，STE 段再整体降档，彻底消除后期震荡。
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = base_lr * (0.05 + 0.95 * cosine)
            optimizer.zero_grad()
            _, acc = self._rollout(layer, inputs, targets, pulse, out_syms, quantize)
            loss = (
                acc["pin"]
                + acc["noemit"]
                + self.ready_weight * acc["ready"]
                + self.still_weight * acc["still"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([layer.weights], max_norm=self.grad_clip)
            optimizer.step()
            with torch.no_grad():
                # 结构性常数回钳：存在波包的两行权重恒为 0（不是训练出来的，是几何约定）
                layer.weights.mul_(weight_gate)
            if self.log_every and (step_idx % self.log_every == 0 or step_idx == total - 1):
                entry = {
                    "step": float(step_idx),
                    "loss": float(loss.item()),
                    "pin": float(acc["pin"].item()),
                    "noemit": float(acc["noemit"].item()),
                    "ready": float(acc["ready"].item()),
                    "ready_max": float(acc["ready_max"].item()),
                    "still": float(acc["still"].item()),
                }
                history.append(entry)
                if self.verbose:
                    print(
                        "[seq-trainer] step={:5d} loss={:.4f} pin={:.4f} noemit={:.4f} "
                        "ready={:.4f} ready_max={:.4f} still={:.6f}{}".format(
                            step_idx,
                            entry["loss"],
                            entry["pin"],
                            entry["noemit"],
                            entry["ready"],
                            entry["ready_max"],
                            entry["still"],
                            " [int8-STE]" if quantize else "",
                        ),
                        flush=True,
                    )
        with torch.no_grad():
            layer.weights.mul_(weight_gate)
            layer.snap_to_torus_lattice()
            layer.strip_training_ledger()
            _, acc_final = self._rollout(layer, inputs, targets, pulse, out_syms, quantize=True)
            max_ready_field_norm = float(torch.sqrt(acc_final["still_max"]).item())
            # 真机 `IDLE_WFI` 判据是 `round(F(r)) == 0`（int8 口径），故用取整后的残差做硬判据，
            # 连续域的 ‖F(r)‖ 只作为参考量落盘（不参与判决）。
            max_ready_step_residual = float(acc_final["ready_step_max"].item())
        final = self.simulate_corpus(layer, canon, pulse_table, out_syms)
        audit: Dict[str, object] = {
            "num_sequences": len(canon),
            "length": int(length),
            "alphabet_size": num_symb,
            "num_packets": int(layer.num_packets),
            "steps": {"continuous": self.steps_continuous, "quantized": self.steps_quantized},
            "loss_weights": {
                "pin": 1.0,
                "noemit": 1.0,
                "ready": self.ready_weight,
                "still": self.still_weight,
            },
            "loss_history": history,
            "train_slot_accuracy": final["slot_accuracy"],
            "train_exact_sequences": final["exact_sequences"],
            "train_emitted": final["emitted"],
            "max_ready_field_norm": round(max_ready_field_norm, 8),
            "max_ready_step_residual": round(max_ready_step_residual, 8),
            "wfi_exact": bool(max_ready_step_residual == 0.0),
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
        """在 int8 环面上逐拍预演（与真机 `tick()` / `run_episode()` 同口径），返回逐序列吐字节结果。"""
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

        逐拍口径与 `PenroseV2Machine.tick()` / `run_episode()` **严格一致**（v2.2.4 修法）：

        1. `pin_event(h)` 先做几何判定（本拍吐字节 / 听诊 / 无事件）；
        2. 只有在「`<listen>` 命中 ∧ 该字节尚未被吞」的那一拍，硬件脉冲才被注入
           （真机 `pop_rx` 就发生在这里）；
        3. 位移由 `round(Δ)` + 模 256 群加法执行，**不**做 `clamp(±127)`（发现 64）；
        4. `IDLE_WFI` = 命中 `<listen>` ∧ 本拍未吞字节 ∧ 位移严格为 0；
        5. 若某个字节在拍预算内始终吞不进去，真机同样死锁在此字节，
           后续字节根本不会进场 ⇒ 预演在此停止并如实返回已吐出的字节。
        """
        levels = sorted(int(s) for s in out_syms.tolist()) if out_syms is not None else []
        zero = torch.zeros(1, dtype=torch.int8, device=self.device)
        pulse = pulse_table.to(torch.int8).to(self.device)
        radius_sq = float(self.pin_radius) ** 2

        def pin_event(state: torch.Tensor) -> Tuple[str, Optional[int]]:
            """
            与真机 `PinTable.query_top1` **逐条同口径**的引脚判定：

            候选顺序 = [全部 `<output>`（按符号升序）, `<listen>`]；取**最小掩码距离**，
            并列时取下标较小者（因此"吐字节"优先于"听"）；超过靶心半径则无事件。
            `<output>` 掩码 = {dim0, dim1}，靶心 = (0, data_level(sym))；
            `<listen>` 掩码 = {dim0, dim1}，靶心 = (0, 0)（总线整体静默）。
            """
            e0 = int(torus_diff(state[BUS_READY_DIM : BUS_READY_DIM + 1], zero)[0].item())
            e1 = int(torus_diff(state[BUS_DATA_DIM : BUS_DATA_DIM + 1], zero)[0].item())
            dists: List[float] = []
            for sym in levels:
                pin = torch.tensor(
                    [sequence_data_value(sym)], dtype=torch.int8, device=self.device
                )
                dv = int(torus_diff(state[BUS_DATA_DIM : BUS_DATA_DIM + 1], pin)[0].item())
                dists.append(float(e0 * e0 + dv * dv))
            dists.append(float(e0 * e0 + e1 * e1))  # <listen>
            best_idx = 0
            best = dists[0]
            for j in range(1, len(dists)):
                if dists[j] < best:
                    best, best_idx = dists[j], j
            if best > radius_sq:
                return "none", None
            if best_idx < len(levels):
                return "output", int(levels[best_idx])
            return "listen", None

        def raw_field(state: torch.Tensor) -> torch.Tensor:
            return torch.round(self._field(layer, state.unsqueeze(0))[0])

        h = torch.zeros(self.dim, dtype=torch.int8, device=self.device)
        out: List[int] = []
        # 拍预算与 `run_episode` 同口径：每字节 8 拍的消化窗口，外加 4 字节的余量。
        budget = 8 * (len(list(inputs)) + 4)
        ticks = 0
        for x in inputs:
            consumed = False
            while ticks < budget:
                ticks += 1
                kind, sym = pin_event(h)
                if kind == "output" and sym is not None:
                    out.append(int(sym))
                raw = raw_field(h)
                # 真机只在 `<listen>` 命中且 rx 非空时 `pop_rx` 并**当拍**注入硬件脉冲；
                # 其余拍只叠加场自身位移（`mpu_step_vector` 的纯场分支）。
                consume_now = kind == "listen" and not consumed
                if consume_now:
                    step_vec = wrap_torus(raw + pulse[int(x)].to(torch.float64))
                    consumed = True
                else:
                    step_vec = wrap_torus(raw)
                step_int = step_vec.to(torch.int8)
                h = torus_add(h, step_int)
                # 引擎 `IDLE_WFI` 判据：命中 `<listen>` ∧ 本拍**未**吞字节 ∧ 位移严格为 0
                if (
                    kind == "listen"
                    and not consume_now
                    and float(step_int.abs().max().item()) == 0.0
                ):
                    break
            if not consumed:
                # 该字节永远吞不进去（真机同样死锁在此字节，后续字节根本不会进场）
                break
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

