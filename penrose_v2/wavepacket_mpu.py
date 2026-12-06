#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2 支柱 5 —— 环面相干波包兼容门面（Wavepacket MPU Facade）
====================================================================
v2.2.2 结构整理后，实现拆分到三个职责单一的模块：

  * `wavepacket_layer.py`   —— 唯一统一基元 ψ_m：前向 / 持久化 / 规范化
  * `wavepacket_trainer.py` —— 反向扩散重整化结晶训练器
  * `wavepacket_algebra.py` —— 合并 / 增量 / 擦除 三律代数算子

本文件保留原导入路径（`from penrose_v2.wavepacket_mpu import ...`）100% 兼容，
自身不承载任何实现（只做 re-export），后续可直接按模块名细化依赖。
"""

from __future__ import annotations

from .wavepacket_algebra import (
    _blank_layer_like,
    _clone_layer,
    _copy_packet,
    _detect_conflicts,
    _grow_on_residual,
    _inverse_particle_kappa,
    _layer_constraint_pairs,
    _prune_dead_packets,
    incremental_update,
    merge_wavepacket_layers,
    packet_key,
    unlearn_wavepacket_samples,
)
from .wavepacket_layer import (
    _MIN_GATE_SUPPORT,
    _MIN_SLICE_SUPPORT,
    _TINY,
    PI_OVER_MOD,
    TWO_PI_OVER_MOD,
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)
from .wavepacket_trainer import DiffusionWavepacketTrainer

# 向后兼容别名（v2.2.1 私有名 → v2.2.2 公开名）
_packet_key = packet_key

__all__ = [
    "TWO_PI_OVER_MOD",
    "PI_OVER_MOD",
    "_TINY",
    "_MIN_GATE_SUPPORT",
    "_MIN_SLICE_SUPPORT",
    "canonicalize_unique_samples",
    "TorusWavepacketLayer",
    "DiffusionWavepacketTrainer",
    "packet_key",
    "_packet_key",
    "_blank_layer_like",
    "_copy_packet",
    "_clone_layer",
    "_layer_constraint_pairs",
    "_detect_conflicts",
    "_prune_dead_packets",
    "_grow_on_residual",
    "_inverse_particle_kappa",
    "merge_wavepacket_layers",
    "incremental_update",
    "unlearn_wavepacket_samples",
]
