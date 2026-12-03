#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 — 纯线性 MPU 与对称 MMIO 运行时
=============================================
* `mpu_step_vector`：对 v 严格线性的环面向量场叠加，零激活函数；
* `StdioBus`：对称有界 FIFO 总线（RX/TX 各一条），四态硬件流控；
* `PenroseV2Machine`：单拍 4 步原子流水线（取址 -> MMIO -> 线性叠加 -> 单写者更新）。

铁律：隐状态唯一写者是 MPU；每拍至多 1 次外部 IO；IO 触发必须同时满足
「Top-1 最近邻」与「靶心半径 ‖δ‖₂ ≤ R/2」两个纯几何条件。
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
    """
    if h.dim() == 1:
        h = h.unsqueeze(0)
    delta_h = torch.zeros_like(h, dtype=torch.float32)
    weight_sum = torch.zeros(h.shape[0], dtype=torch.float32, device=h.device)
    for layer in layers:
        if layer is None or len(layer) == 0:
            continue
        idx, delta, mask = layer.query_radius(h, radius, max_k=max_k)
        if idx.numel() == 0:
            continue
        weights = isotropic_kernel_weights(delta, radius) * mask.to(torch.float32)
        v_src = layer.v_int8.to(torch.float32) if quantize_v else layer.v
        delta_h = delta_h + (weights.unsqueeze(-1) * v_src[idx]).sum(dim=1)
        weight_sum = weight_sum + weights.sum(dim=1)
    return delta_h, weight_sum > 0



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

    # ------------------------------------------------------------------ 配置
    def set_pulse_table(self, pulse_table: torch.Tensor) -> None:
        self.pulse_table = pulse_table.to(torch.int8).to(self.device)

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
        """Top-1 且踩进靶心半径 R/2 的引脚微专家，才允许触发外部 IO。"""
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

        layers = self._layers() + ([transient] if transient is not None else [])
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

