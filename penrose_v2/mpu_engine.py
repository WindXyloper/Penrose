#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 / v2.2 — 纯线性 MPU 与对称 MMIO 运行时
====================================================
* `mpu_step_vector`：对 v 严格线性的环面向量场叠加，零激活函数；
* `StdioBus`：对称有界 FIFO 总线（RX/TX 各一条），四态硬件流控；
* `PinTable`（v2.2 新增）：把「引脚」从微专家流形里剥离成独立环面靶心表，
  于是任何向量场后端（微专家层 / 波包层 / 位平面森林）都能驱动同一套 MMIO；
* `PenroseV2Machine`：单拍 4 步原子流水线（取址 -> MMIO -> 线性叠加 -> 单写者更新）。

铁律：隐状态唯一写者是 MPU；每拍至多 1 次外部 IO；IO 触发必须同时满足
「Top-1 最近邻」与「靶心半径 ‖δ‖₂ ≤ R/2」两个纯几何条件。

v2.2 后端插件协议（向量场与 MMIO 彻底解耦）：
任何对象只要暴露 `field_step(h, quantize_v=True) -> (delta_h [B,D] float, has_hit [B] bool)`
即可被 `mpu_step_vector` 直接接入（`TorusWavepacketLayer` / `ResidualBitPlaneForest`…），
未实现该方法的对象自动退回 v2.0 的 `query_radius` 微专家检索路径。
"""

from __future__ import annotations

from collections import deque
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .manifold_store import ManifoldLayer, PinSpec
from .torus_math import (
    clamp_v_int8,
    isotropic_kernel_weights,
    make_hadamard_pulses,
    torus_add,
    torus_diff,
    torus_l2_sq,
)


class BusState(Enum):
    """硬件总线四态（对标真实 CPU UART 流控）。"""

    RUNNING = "RUNNING"
    IDLE_WFI = "IDLE_WFI"
    STALLED_TX_FULL = "STALLED_TX_FULL"
    VACUUM_RESET = "VACUUM_RESET"


class StdioBus:
    """
    对称 stdio 总线：`stdin`(RX) 与 `stdout`(TX) 两条结构完全对称的有界 FIFO。

    * 收发单位均为单个符号（一个 UTF-8 字节 / 一个字母表下标）；
    * RX 读走即删，绝不作为历史上下文回喂；
    * TX 满时 `push_tx` 返回 False，调用方必须背压暂停本拍（绝不丢字）。
    """

    def __init__(self, rx_capacity: int = 64, tx_capacity: int = 64) -> None:
        self.rx_capacity = int(rx_capacity)
        self.tx_capacity = int(tx_capacity)
        self._rx: deque = deque()
        self._tx: deque = deque()
        self.state = BusState.RUNNING
        self.rx_total = 0
        self.tx_total = 0
        self.stall_events = 0

    @property
    def rx_pending(self) -> bool:
        return len(self._rx) > 0

    @property
    def rx_len(self) -> int:
        return len(self._rx)

    @property
    def tx_len(self) -> int:
        return len(self._tx)

    @property
    def tx_full(self) -> bool:
        return len(self._tx) >= self.tx_capacity

    def push_rx(self, symbol: int) -> bool:
        if len(self._rx) >= self.rx_capacity:
            return False
        self._rx.append(int(symbol))
        self.rx_total += 1
        return True

    def extend_rx(self, symbols: Sequence[int]) -> int:
        accepted = 0
        for sym in symbols:
            if not self.push_rx(int(sym)):
                break
            accepted += 1
        return accepted

    def pop_rx(self) -> Optional[int]:
        if not self._rx:
            return None
        return int(self._rx.popleft())

    def push_tx(self, symbol: int) -> bool:
        if self.tx_full:
            self.stall_events += 1
            return False
        self._tx.append(int(symbol))
        self.tx_total += 1
        return True

    def drain_tx(self) -> List[int]:
        out = list(self._tx)
        self._tx.clear()
        return out

    def reset(self) -> None:
        self._rx.clear()
        self._tx.clear()
        self.state = BusState.RUNNING

    def snapshot(self) -> Dict[str, float]:
        return {
            "rx_len": float(self.rx_len),
            "tx_len": float(self.tx_len),
            "rx_total": float(self.rx_total),
            "tx_total": float(self.tx_total),
            "stall_events": float(self.stall_events),
        }


class PinTable:
    """
    通用几何 MMIO 引脚表（v2.2）：把「引脚」从微专家流形里彻底剥离成独立环面靶心表。

    每条引脚记录：
      * `u`          int8  [P, D] —— 环面靶心坐标；
      * `pin_type`   int8  [P]    —— `PinSpec.PIN_LISTEN / PIN_OUTPUT / PIN_COMMIT`；
      * `pin_symbol` int32 [P]    —— 该引脚读/写的外部符号；
      * `radius`     float32 [P]  —— 靶心半径（默认 0.5·机器半径，与 v2.0 的 R/2 同一尺子）；
      * `dim_mask`   bool  [P, D] —— 可选总线维掩码（False 的维度不参与距离 ⇒ 该维通配）。

    触发律与 v2.0 铁律逐字相同：**全局 Top-1 最近邻**且 `‖δ ⊙ mask‖₂ ≤ radius`，
    每拍至多 1 次外部 IO。子空间引脚（例如「只要求阶段维 = 96、其余维通配」）由
    `dim_mask` 原生表达，因此引擎内部绝不硬编码任何任务维名或阶段常量。
    """

    def __init__(self, dim: int, device: str = "cpu") -> None:
        self.dim = int(dim)
        self.device = torch.device(device)
        self.u = torch.zeros((0, self.dim), dtype=torch.int8, device=self.device)
        self.pin_type = torch.zeros((0,), dtype=torch.int8, device=self.device)
        self.pin_symbol = torch.full((0,), -1, dtype=torch.int32, device=self.device)
        self.radius = torch.zeros((0,), dtype=torch.float32, device=self.device)
        self.dim_mask = torch.zeros((0, self.dim), dtype=torch.bool, device=self.device)

    def __len__(self) -> int:
        return int(self.u.shape[0])

    @property
    def num_pins(self) -> int:
        return int(self.u.shape[0])

    def add(
        self,
        u: torch.Tensor,
        pin_type: int,
        pin_symbol: int = -1,
        radius: Optional[float] = None,
        dim_mask: Optional[torch.Tensor] = None,
        default_radius: float = 20.0,
    ) -> int:
        """追加一条引脚，返回其下标（同一坐标 + 同一掩码重复注册按后写覆盖）。"""
        row = u.to(torch.int8).to(self.device).reshape(1, self.dim)
        mask = (
            torch.ones((1, self.dim), dtype=torch.bool, device=self.device)
            if dim_mask is None
            else dim_mask.to(torch.bool).to(self.device).reshape(1, self.dim)
        )
        rad = float(default_radius if radius is None else radius)
        if len(self) > 0:
            same = (torus_diff(self.u, row.expand_as(self.u)).abs().sum(dim=1) == 0) & (
                self.dim_mask == mask
            ).all(dim=1)
            if bool(same.any()):
                existing = int(torch.nonzero(same, as_tuple=False)[0].item())
                self.pin_type[existing] = int(pin_type)
                self.pin_symbol[existing] = int(pin_symbol)
                self.radius[existing] = rad
                return existing
        self.u = torch.cat([self.u, row], dim=0)
        self.pin_type = torch.cat(
            [self.pin_type, torch.tensor([int(pin_type)], dtype=torch.int8, device=self.device)],
            dim=0,
        )
        self.pin_symbol = torch.cat(
            [self.pin_symbol, torch.tensor([int(pin_symbol)], dtype=torch.int32, device=self.device)],
            dim=0,
        )
        self.radius = torch.cat(
            [self.radius, torch.tensor([rad], dtype=torch.float32, device=self.device)], dim=0
        )
        self.dim_mask = torch.cat([self.dim_mask, mask], dim=0)
        return len(self) - 1

    def add_many(
        self,
        states: Sequence[torch.Tensor],
        pin_type: int,
        symbols: Optional[Sequence[int]] = None,
        radius: Optional[float] = None,
        default_radius: float = 20.0,
    ) -> List[int]:
        """批量注册同类型引脚（同一套几何触发律，零任务语义）。"""
        out: List[int] = []
        for k, state in enumerate(states):
            sym = -1 if symbols is None else int(symbols[k])
            out.append(
                self.add(
                    state,
                    pin_type,
                    pin_symbol=sym,
                    radius=radius,
                    default_radius=default_radius,
                )
            )
        return out

    def query_top1(
        self, h: torch.Tensor, default_radius: float = 20.0
    ) -> Optional[Dict[str, object]]:
        """返回环面 Top-1 且落在靶心半径内的引脚事件；否则 None（真空/未命中）。"""
        if len(self) == 0:
            return None
        h_row = h.to(torch.int8).to(self.device).reshape(1, self.dim)
        delta = torus_diff(self.u, h_row.expand_as(self.u)).to(torch.float32)
        dist = torch.sqrt(((delta * delta) * self.dim_mask.to(torch.float32)).sum(dim=-1) + 1e-12)
        best_dist, best_idx = torch.min(dist, dim=0)
        idx = int(best_idx.item())
        if float(best_dist.item()) > float(self.radius[idx].item()):
            return None
        return {
            "index": idx,
            "pin": int(self.pin_type[idx].item()),
            "symbol": int(self.pin_symbol[idx].item()),
            "dist": float(best_dist.item()),
        }

    def to_dict(self) -> Dict[str, object]:
        """导出为纯 Python 容器（`torch.load(weights_only=True)` 安全）。"""
        return {
            "dim": int(self.dim),
            "u": [[int(x) for x in row] for row in self.u.detach().cpu().tolist()],
            "pin_type": [int(x) for x in self.pin_type.detach().cpu().tolist()],
            "pin_symbol": [int(x) for x in self.pin_symbol.detach().cpu().tolist()],
            "radius": [float(x) for x in self.radius.detach().cpu().tolist()],
            "dim_mask": [[bool(x) for x in row] for row in self.dim_mask.detach().cpu().tolist()],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object], device: str = "cpu") -> "PinTable":
        table = cls(int(payload["dim"]), device=device)
        rows = payload["u"]
        if rows:
            table.u = torch.tensor(rows, dtype=torch.int8, device=table.device)
            table.pin_type = torch.tensor(
                payload["pin_type"], dtype=torch.int8, device=table.device
            )
            table.pin_symbol = torch.tensor(
                payload["pin_symbol"], dtype=torch.int32, device=table.device
            )
            table.radius = torch.tensor(payload["radius"], dtype=torch.float32, device=table.device)
            table.dim_mask = torch.tensor(
                payload["dim_mask"], dtype=torch.bool, device=table.device
            )
        return table



def mpu_step_vector(
    h: torch.Tensor,
    layers: Sequence[ManifoldLayer],
    radius: float,
    max_k: int = 32,
    quantize_v: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    纯线性 MPU 单步：返回 (delta_h float32 [B,D], has_hit bool [B])。

    Δh = Σ_{layer} Σ_{i∈S(h)} w(‖δ_i‖) · v_i ，严格区分 S ≠ ∅ 与真真空。

    后端插件：任一 `layer` 只要暴露 `field_step(h, quantize_v=...)`，就直接按其返回值
    `(delta [B,D], has_hit [B])` 叠加（波包层 / 位平面森林），无需伪造微专家表；
    否则退回 v2.0 的 `query_radius` 球核叠加。
    """
    if h.dim() == 1:
        h = h.unsqueeze(0)
    delta_h = torch.zeros_like(h, dtype=torch.float32)
    hit = torch.zeros(h.shape[0], dtype=torch.bool, device=h.device)
    for layer in layers:
        if layer is None:
            continue
        field_step = getattr(layer, "field_step", None)
        if callable(field_step):
            delta_f, hit_f = field_step(h, quantize_v=quantize_v)
            delta_h = delta_h + delta_f.to(dtype=torch.float32, device=h.device)
            hit = hit | hit_f.to(device=h.device, dtype=torch.bool)
            continue
        if len(layer) == 0:
            continue
        idx, delta, mask = layer.query_radius(h, radius, max_k=max_k)
        if idx.numel() == 0:
            continue
        weights = isotropic_kernel_weights(delta, radius) * mask.to(torch.float32)
        v_src = layer.v_int8.to(torch.float32) if quantize_v else layer.v
        delta_h = delta_h + (weights.unsqueeze(-1) * v_src[idx]).sum(dim=1)
        hit = hit | (weights.sum(dim=1) > 0)
    return delta_h, hit



# ---------------------------------------------------------------------------- #
# 整机 checkpoint 的载荷编解码（纯容器，无 pickle 风险）
# ---------------------------------------------------------------------------- #
def _manifold_to_payload(layer: ManifoldLayer) -> Dict[str, object]:
    return {
        "u": layer.u.detach().cpu(),
        "v": layer.v.detach().cpu(),
        "pin_type": layer.pin_type.detach().cpu(),
        "pin_symbol": layer.pin_symbol.detach().cpu(),
    }


def _manifold_from_payload(payload: Dict[str, object], device: torch.device) -> ManifoldLayer:
    layer = ManifoldLayer.from_tensors(
        payload["u"].to(torch.int8),
        v=payload["v"].to(torch.float32),
        pin_type=payload["pin_type"].to(torch.int8),
        pin_symbol=payload["pin_symbol"].to(torch.int32),
        device=str(device),
    )
    return layer


def _field_registry() -> Dict[str, object]:
    """向量场后端的惰性注册表（避免核心模块在 import 期反向依赖任何后端模块）。

    注册项与 `field_step(h, quantize_v) -> (Δh, has_hit)` 插件协议严格一一对应：
    每个后端都必须同时实现 `to_dict()` / `from_dict()`，整机 `save_checkpoint` 才闭合。
    """
    from .bitplane_forest import ResidualBitPlaneForest
    from .wavepacket_layer import TorusWavepacketLayer

    return {
        "TorusWavepacketLayer": TorusWavepacketLayer,
        "ResidualBitPlaneForest": ResidualBitPlaneForest,
    }


def _field_to_payload(field: Optional[object]) -> Optional[Dict[str, object]]:
    if field is None:
        return None
    to_dict = getattr(field, "to_dict", None)
    if not callable(to_dict):
        raise TypeError(f"向量场后端 {type(field).__name__} 未实现 to_dict()，无法整机存盘。")
    return {"kind": type(field).__name__, "payload": to_dict()}


def _field_from_payload(
    payload: Optional[Dict[str, object]], device: torch.device
) -> Optional[object]:
    if payload is None:
        return None
    registry = _field_registry()
    cls = registry.get(str(payload["kind"]))
    if cls is None:
        raise KeyError(f"未知的向量场后端类型: {payload['kind']}")
    return cls.from_dict(payload["payload"], device=str(device))


class PenroseV2Machine:
    """
    v2.0 最小完备机器：只读底座 + 会话流形 + 对称 stdio 总线。

    单拍 4 步原子流水线：
      [1] 取址：查底座与会话流形邻域，取全局 Top-1 最近微专家；
      [2] MMIO：Top-1 且 ‖δ‖₂ ≤ R/2 的引脚微专家触发，每拍至多 1 次外部 IO；
      [3] 线性叠加：Δh = Σ w(‖δ_i‖)·v_i（含 1 拍瞬态输入微专家）；
      [4] 单写者更新：h ← torus_add(h, round(Δh))；真空则归零并置 VACUUM_RESET。
    """

    def __init__(
        self,
        dim: int = 16,
        radius: float = 40.0,
        device: str = "cpu",
        max_k: int = 32,
        rx_capacity: int = 64,
        tx_capacity: int = 64,
        num_symbols: int = 2,
        pulse_amplitude: int = 32,
    ) -> None:
        self.dim = int(dim)
        self.radius = float(radius)
        self.device = torch.device(device)
        self.max_k = int(max_k)
        self.m_base = ManifoldLayer(self.dim, device=str(self.device))
        self.m_ctx_sess = ManifoldLayer(self.dim, device=str(self.device))
        self.pulse_table = make_hadamard_pulses(
            num_symbols, self.dim, amplitude=pulse_amplitude, device=self.device
        )
        self.bus = StdioBus(rx_capacity=rx_capacity, tx_capacity=tx_capacity)
        self.h = torch.zeros(self.dim, dtype=torch.int8, device=self.device)
        self.tick_count = 0
        self.vacuum_events = 0
        self.base = self.m_base  # 便捷别名（训练器 / 测试用）
        # v2.2：MMIO 引脚表 + 可插拔向量场后端（与微专家底座可同时存在、纯线性叠加）。
        self.pins: Optional[PinTable] = None
        self.base_field: Optional[object] = None
        self.ctx_field: Optional[object] = None

    # ------------------------------------------------------------------ 配置
    def set_pulse_table(self, pulse_table: torch.Tensor) -> None:
        self.pulse_table = pulse_table.to(torch.int8).to(self.device)

    def set_pin_table(self, pins: Optional[PinTable]) -> None:
        """挂载通用几何引脚表（v2.2）；传 None 则退回 v2.0 的引脚微专家检索。"""
        self.pins = pins

    def attach_base_field(self, field: Optional[object]) -> None:
        """挂载底座向量场后端（`field_step` 协议对象，例如 `TorusWavepacketLayer`）。"""
        self.base_field = field

    def attach_ctx_field(self, field: Optional[object]) -> None:
        """挂载会话覆盖向量场后端，与底座纯线性叠加（OverlayFS 语义）。"""
        self.ctx_field = field

    def pulse(self, symbol: int) -> torch.Tensor:
        return self.pulse_table[int(symbol)].to(torch.int8)

    def reset_hidden(self) -> None:
        self.h = torch.zeros(self.dim, dtype=torch.int8, device=self.device)

    def push_input(self, symbol_ids: Sequence[int]) -> int:
        """仅入队 stdin，绝不触碰 h（异步输入端口）。"""
        return self.bus.extend_rx(symbol_ids)

    # ------------------------------------------------------------------ 取址
    def _layers(self) -> List[ManifoldLayer]:
        return [self.m_base, self.m_ctx_sess]

    def _field_layers(self) -> List[object]:
        """参与单步线性叠加的全部向量场后端（微专家层 + 可插拔波包/森林层）。"""
        out: List[object] = [self.m_base, self.m_ctx_sess]
        for field in (self.base_field, self.ctx_field):
            if field is not None:
                out.append(field)
        return out

    def nearest_expert(self) -> Optional[Tuple[ManifoldLayer, int, float]]:
        """返回 (layer, index, dist) —— 半径内全局 Top-1；无邻居返回 None。"""
        query = self.h.unsqueeze(0)
        best: Optional[Tuple[ManifoldLayer, int, float]] = None
        best_d2 = float("inf")
        for layer in self._layers():
            if len(layer) == 0:
                continue
            idx, delta, mask = layer.query_radius(query, self.radius, max_k=1)
            if idx.numel() == 0 or not bool(mask[0, 0]):
                continue
            d2 = float(torus_l2_sq(delta)[0, 0].item())
            if d2 < best_d2:
                best_d2 = d2
                best = (layer, int(idx[0, 0].item()), d2 ** 0.5)
        return best

    def _pin_event(self) -> Optional[Dict[str, object]]:
        """Top-1 且踩进靶心半径的引脚才允许触发外部 IO（通用引脚表优先）。"""
        if self.pins is not None and len(self.pins) > 0:
            return self.pins.query_top1(self.h, default_radius=0.5 * self.radius)
        near = self.nearest_expert()
        if near is None:
            return None
        layer, idx, dist = near
        pin = int(layer.pin_type[idx].item())
        if pin == PinSpec.PIN_NONE:
            return None
        if dist > 0.5 * self.radius:
            return None
        return {
            "layer": layer,
            "index": idx,
            "pin": pin,
            "symbol": int(layer.pin_symbol[idx].item()),
            "dist": dist,
        }


    # ------------------------------------------------------------------ 单拍
    def tick(self) -> Dict[str, object]:
        h_prev = self.h.clone()
        info: Dict[str, object] = {
            "h_prev": h_prev.tolist(),
            "h_next": h_prev.tolist(),
            "emitted": None,
            "consumed": None,
            "vacuum_reset": False,
            "delta_norm": 0.0,
            "bus_state": BusState.RUNNING.value,
            "pin": "none",
            "nearest_dist": None,
        }
        event = self._pin_event()
        transient: Optional[ManifoldLayer] = None
        if event is not None:
            info["pin"] = PinSpec.NAMES.get(int(event["pin"]), "none")
            info["nearest_dist"] = float(event["dist"])
            if int(event["pin"]) == PinSpec.PIN_OUTPUT:
                symbol = int(event["symbol"])
                if not self.bus.push_tx(symbol):
                    self.bus.state = BusState.STALLED_TX_FULL
                    info["bus_state"] = BusState.STALLED_TX_FULL.value
                    return info
                info["emitted"] = symbol
            elif int(event["pin"]) == PinSpec.PIN_LISTEN:
                symbol = self.bus.pop_rx()
                if symbol is not None:
                    transient = ManifoldLayer(self.dim, device=str(self.device))
                    transient.add_or_merge(
                        h_prev.unsqueeze(0),
                        self.pulse(symbol).to(torch.float32).unsqueeze(0),
                    )
                    info["consumed"] = int(symbol)

        layers = self._field_layers() + ([transient] if transient is not None else [])
        delta_h, has_hit = mpu_step_vector(h_prev, layers, self.radius, max_k=self.max_k)
        info["delta_norm"] = float(delta_h[0].norm().item())

        if not bool(has_hit[0]):
            self.h = torch.zeros_like(h_prev)
            self.vacuum_events += 1
            info["vacuum_reset"] = True
            self.bus.state = BusState.VACUUM_RESET
        else:
            step = torch.round(delta_h[0]).to(torch.int32)
            self.h = torus_add(h_prev, step)
            if float(step.abs().max().item()) == 0.0 and info["consumed"] is None:
                self.bus.state = (
                    BusState.IDLE_WFI if info["pin"] == "listen" else BusState.RUNNING
                )
            else:
                self.bus.state = BusState.RUNNING
        info["h_next"] = self.h.tolist()
        info["bus_state"] = self.bus.state.value
        self.tick_count += 1
        return info

    def run_until_idle(self, max_ticks: int = 64) -> List[Dict[str, object]]:
        """连续推进直到进入 IDLE_WFI（或达到 max_ticks 上限），返回全部拍审计记录。"""
        trace: List[Dict[str, object]] = []
        for _ in range(int(max_ticks)):
            info = self.tick()
            trace.append(info)
            if info["bus_state"] == BusState.IDLE_WFI.value:
                break
        return trace

    # ------------------------------------------------------------------ 完整回合
    def run_episode(
        self,
        inputs: Sequence[int],
        max_ticks: int = 128,
        stall_after: Optional[Sequence[int]] = None,
    ) -> Dict[str, object]:
        """
        完整回合：复位 h -> 逐字节灌入 -> 每字节推进到 WFI，可选在指定位置插入空 stdin 停顿拍。

        `stall_after` 中的位置 i 表示“消化完第 i 个输入符号后插入 1 拍空输入停顿”，
        用于验证 `<listen>` 不动点在停顿拍下的零漂移。
        """
        self.reset_hidden()
        self.bus.reset()
        emitted: List[int] = []
        trace: List[Dict[str, object]] = []
        stall_records: List[Dict[str, object]] = []
        stalls = set(int(x) for x in (stall_after or []))
        budget = int(max_ticks)
        for position, symbol in enumerate(inputs, start=1):
            if not self.bus.push_rx(int(symbol)):
                break
            while len(trace) < budget:
                info = self.tick()
                trace.append(info)
                if info["emitted"] is not None:
                    emitted.append(int(info["emitted"]))
                if info["bus_state"] == BusState.IDLE_WFI.value:
                    break
            if position in stalls:
                h_before = self.h.clone()
                idle_info = self.tick()
                trace.append(idle_info)
                drift = torus_diff(self.h, h_before).to(torch.float32).norm().item()
                stall_records.append(
                    {
                        "after_input": position,
                        "drift": float(drift),
                        "bus_state": idle_info["bus_state"],
                    }
                )
        return {
            "emitted": emitted,
            "ticks": len(trace),
            "final_h": self.h.tolist(),
            "stall_records": stall_records,
            "trace": trace,
        }

    def snapshot(self) -> Dict[str, object]:
        return {
            "dim": self.dim,
            "radius": self.radius,
            "h": self.h.tolist(),
            "ticks": self.tick_count,
            "vacuum_events": self.vacuum_events,
            "base": self.m_base.pin_summary(),
            "ctx_sess": self.m_ctx_sess.pin_summary(),
            "bus": self.bus.snapshot(),
        }

    # ------------------------------------------------------------------ 整机存盘
    def save_checkpoint(self, path: str) -> str:
        """整机 checkpoint：微专家层 + 引脚表 + 脉冲表 + 波包/森林后端，单文件存盘。"""
        payload: Dict[str, object] = {
            "format": "penrose_v2_machine/1",
            "dim": int(self.dim),
            "radius": float(self.radius),
            "max_k": int(self.max_k),
            "h": self.h.detach().cpu(),
            "tick_count": int(self.tick_count),
            "vacuum_events": int(self.vacuum_events),
            "pulse_table": self.pulse_table.detach().cpu(),
            "m_base": _manifold_to_payload(self.m_base),
            "m_ctx_sess": _manifold_to_payload(self.m_ctx_sess),
            "pins": None if self.pins is None else self.pins.to_dict(),
            "base_field": _field_to_payload(self.base_field),
            "ctx_field": _field_to_payload(self.ctx_field),
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(cls, path: str, device: Optional[str] = None) -> "PenroseV2Machine":
        """从 checkpoint 逐 bit 还原整机（含波包底座与会话覆盖层）。"""
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 2.0 无 weights_only 形参
            payload = torch.load(path, map_location="cpu")
        machine = cls(
            dim=int(payload["dim"]),
            radius=float(payload["radius"]),
            device=str(device or "cpu"),
            max_k=int(payload["max_k"]),
        )
        machine.h = payload["h"].to(torch.int8).to(machine.device)
        machine.pulse_table = payload["pulse_table"].to(torch.int8).to(machine.device)
        machine.tick_count = int(payload["tick_count"])
        machine.vacuum_events = int(payload["vacuum_events"])
        machine.m_base = _manifold_from_payload(payload["m_base"], machine.device)
        machine.m_ctx_sess = _manifold_from_payload(payload["m_ctx_sess"], machine.device)
        machine.base = machine.m_base
        pins_payload = payload.get("pins")
        machine.pins = (
            None
            if pins_payload is None
            else PinTable.from_dict(pins_payload, device=str(machine.device))
        )
        machine.base_field = _field_from_payload(payload.get("base_field"), machine.device)
        machine.ctx_field = _field_from_payload(payload.get("ctx_field"), machine.device)
        return machine

