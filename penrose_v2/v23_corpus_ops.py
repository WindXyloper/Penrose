#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Penrose v2.3-zeta — 缺口 6：真实公开语料上的多尺度编码 / 世界流形 / 双向引力反演
===============================================================================

四个算子（全部严格复用 v2.3 已核验的环面代数与稀疏图册求解器，零新求解器）：

* `OpenUTF8MultiScaleCodec`  —— 原始 UTF-8 字符串 → `1024` 维多尺度环面向量（G6-2/3/4）；
* `RealCorpusManifoldEngine` —— `AtlasBlockLedger` + `TorusWavepacketAtlas` 真实 KG 引擎（G6-1）；
* `MultiScaleFeatureCatcher` —— 单一候选池 + Group-L1 尺度竞争 / 精确凋亡审计（G6-2/3/4）；
* `GravitationalKeyInverter` —— **只有正向场**的 Key↔Value 引力反演（G6-3）。

铁律（本模块自证）：
1. **零 `json` / 零 `xml` / 零 `re` 导入**：G6-4 的外壳免疫绝不可能是「解析剥离」出来的，
   全部特征都由**原始字符流的局部窗口**直接给出（`extract_multiscale_features`）；
2. **零计数、零顺序、零随机**：所有映射 `blake2b` 定序；波包存在幅度饱和为常数，
   重复出现不累加（幂等集合语义）；`count` 类属性一律不参与任何几何量；
3. **零手工词表**：微/中/宏三尺度特征由「字符 / 字符 2-gram / 字符 3-gram / 跳字 2-gram /
   标点邻接 / 子句长度分桶 / 标点共现 / 无解析结构外壳」这些**纯硬件尺度算子**枚举得到。
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .torus_math import torus_add, torus_diff  # noqa: F401  (供下游 probe 复用同一口径)
from .v23_atlas_ops import (
    AtlasBlockLedger,
    TorusWavepacketAtlas,
    build_layer_from_rows,
)
from .v23_field_ops import AnnealedGravityRelaxer, smooth_torus_diff
from .v23_m1_ops import (
    SelfOrganizingWorldManifold,
    UnifiedWorldCodec,
    VersionedKnowledgeGraph,
    wrap_int8,
)
from .wavepacket_layer import TorusWavepacketLayer

_MOD = 256.0
# 单维码幅真空律：`κ_d ≥ ln(1/η) / sin²(π·48/256)`（发现 89 / M1-1 已核验，非旋钮）
KAPPA_LAW = math.log(1.0 / 0.05) / (math.sin(math.pi * 48.0 / _MOD) ** 2)
TEXT_DIM = 1024
TEXT_AMPLITUDE = 48.0
SCALE_RANGES: Dict[str, Tuple[int, int]] = {
    "micro": (0, 320),
    "meso": (320, 704),
    "macro": (704, 960),
}
BUS_RANGE: Tuple[int, int] = (960, 1024)

# 中文/句读的**字符类**（不是词表：这是 Unicode 区段与标点类的硬件事实）
_CJK_RANGES: Tuple[Tuple[int, int], ...] = (
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x3005, 0x3007),
)
_CLAUSE_MARKS = frozenset("，。？！；：、…—")
_STRUCT_MARKS = frozenset("，。？！；：、…—“”‘’（）《》〈〉「」『』")


def is_cjk(ch: str) -> bool:
    code = ord(ch)
    for lo, hi in _CJK_RANGES:
        if lo <= code <= hi:
            return True
    return False


def len_bin(count: int) -> str:
    """局部子句长度分桶（TO_ACT §2.1 的硬件报告口径，绝不除以整串总长）。"""
    if count <= 4:
        return "1-4"
    if count <= 8:
        return "5-8"
    if count <= 14:
        return "9-14"
    if count <= 24:
        return "15-24"
    return "25+"


class OpenUTF8MultiScaleCodec:
    r"""`1024` 维多尺度纯哈希编码器（零训练、零解析、零计数）。

    子空间划分（纯硬件尺度总线，零任务语义）：

    * `0..319`   `micro`：单字符 / 相邻字符 2-gram；
    * `320..703` `meso` ：字符 3-gram / 跳字 2-gram / 标点邻接三元组；
    * `704..959` `macro`：局部子句长度分桶 + 相邻节奏转移 + 段内标点共现 + 无解析结构外壳；
    * `960..1023` 只读查询总线（`format` 等结构查询脉冲，`free_mask = False`）。

    **幂等性**：同一特征重复出现只保留一次（`vec[axis] = +48` 饱和赋值，绝不累加）。
    """

    def __init__(self, text_dim: int = TEXT_DIM, amplitude: float = TEXT_AMPLITUDE,
                 device: str = "cpu") -> None:
        self.text_dim = int(text_dim)
        self.amplitude = float(amplitude)
        self.device = torch.device(device)
        self.free_mask = torch.zeros(self.text_dim, dtype=torch.bool, device=self.device)
        self.free_mask[SCALE_RANGES["micro"][1]:BUS_RANGE[1]] = True  # micro+meso+macro 可塑
        self.scale_masks = {
            name: torch.zeros(self.text_dim, dtype=torch.bool, device=self.device)
            for name in SCALE_RANGES
        }
        for name, (lo, hi) in SCALE_RANGES.items():
            self.scale_masks[name][lo:hi] = True
        self.bus_mask = torch.zeros(self.text_dim, dtype=torch.bool, device=self.device)
        self.bus_mask[BUS_RANGE[0]:BUS_RANGE[1]] = True

    # ------------------------------------------------------------------ 哈希轴
    @staticmethod
    def digest(tag: str) -> bytes:
        return hashlib.blake2b(str(tag).encode("utf-8"), digest_size=16).digest()

    def axis_of(self, tag: str, low: int, high: int) -> int:
        span = int(high - low)
        raw = int.from_bytes(self.digest(tag)[:8], "big")
        return int(low) + raw % span

    # ------------------------------------------------------------------ 特征
    @staticmethod
    def _micro_features(raw: str) -> List[str]:
        """`micro`：单字符（去空白）+ 相邻字符 2-gram（两侧都非空白，绝不跨句拼接）。"""
        chars = [ch for ch in raw if not ch.isspace()]
        feats = {f"c1:{ch}" for ch in chars}
        for i in range(len(chars) - 1):
            feats.add(f"c2:{chars[i]}{chars[i + 1]}")
        return sorted(feats)

    @staticmethod
    def _sentences(raw: str) -> List[str]:
        out: List[str] = []
        buf: List[str] = []
        for ch in raw:
            if ch in "。！？；…\n":
                if buf:
                    out.append("".join(buf))
                    buf = []
                continue
            buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    @classmethod
    def _meso_features(cls, raw: str) -> List[str]:
        """`meso`：字符 3-gram / 跳字 2-gram（同句内）/ 标点邻接（局部窗口，无解析）。"""
        feats: set = set()
        for sentence in cls._sentences(raw):
            chars = [ch for ch in sentence if not ch.isspace()]
            for i in range(len(chars) - 2):
                feats.add("c3:" + "".join(chars[i:i + 3]))
                feats.add(f"sk:{chars[i]}_{chars[i + 2]}")
            for i, ch in enumerate(chars):
                if ch in _CLAUSE_MARKS:
                    if i + 1 < len(chars):
                        feats.add(f"pa:{ch}{chars[i + 1]}")
                        feats.add("pc:" + ch + "".join(chars[i + 1:i + 3]))
                    if i - 1 >= 0:
                        feats.add(f"pb:{chars[i - 1]}{ch}")
        return sorted(feats)

    @staticmethod
    def _shell_features(raw: str) -> List[str]:
        r"""**无解析**结构外壳特征：只看局部窗口里是否出现成对包裹符 / 属性赋值形态。

        绝不调用 `json.loads` / `xml.etree` / 正则：只做字符串包含与括号深度计数。
        """
        feats: set = set()
        if "{" in raw and "}" in raw:
            feats.add("shell:brace_pair")
        if '":' in raw or '": ' in raw:
            feats.add("shell:quote_colon")
        if '","' in raw:
            feats.add("shell:quote_comma")
        if "</" in raw and ">" in raw:
            feats.add("shell:close_tag")
        if "<" in raw and "=" in raw and '"' in raw:
            feats.add("shell:attr_eq")
        if raw.lstrip().startswith("{") and raw.rstrip().endswith("}"):
            feats.add("shell:outer_brace")
        if raw.lstrip().startswith("<") and raw.rstrip().endswith(">"):
            feats.add("shell:outer_tag")
        depth = 0
        peak = 0
        for ch in raw:
            if ch == "{":
                depth += 1
                peak = max(peak, depth)
            elif ch == "}":
                depth = max(0, depth - 1)
        if peak >= 2:
            feats.add(f"shell:brace_depth_{peak}")
        return sorted(feats)

    @classmethod
    def _macro_features(cls, raw: str) -> List[str]:
        """`macro`：局部子句长度分桶 + 相邻节奏转移 + 段内标点共现 + 无解析结构外壳。"""
        feats: set = set()
        bins: List[str] = []
        clause: List[str] = []
        for ch in raw + "\n":
            if ch in _CLAUSE_MARKS or ch in "。！？；\n":
                cjk = sum(1 for x in clause if is_cjk(x))
                if cjk > 0:
                    bucket = len_bin(cjk)
                    feats.add(f"L:{bucket}")
                    bins.append(bucket)
                clause = []
                continue
            clause.append(ch)
        for prev, cur in zip(bins, bins[1:]):
            feats.add(f"R:{prev}>{cur}")
        for para in raw.split("\n"):
            present = sorted({ch for ch in para if ch in _STRUCT_MARKS})
            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    feats.add(f"P:{present[i]}{present[j]}")
        feats.update(cls._shell_features(raw))
        return sorted(feats)

    @classmethod
    def extract_multiscale_features(cls, raw: str) -> Dict[str, List[str]]:
        """三尺度幂等特征集合（**同一批特征**同时供编码 / 文风签名 / 审计使用）。"""
        text = str(raw)
        return {
            "micro": cls._micro_features(text),
            "meso": cls._meso_features(text),
            "macro": cls._macro_features(text),
        }

    # ------------------------------------------------------------------ 编码
    def encode_multiscale_text(
        self, raw: str, dtype: torch.dtype = torch.float64
    ) -> torch.Tensor:
        r"""原始字符串 → `[1024]` 环面向量：`vec[axis] = +48`（存在即饱和，重复不累加）。"""
        vec = torch.zeros(self.text_dim, dtype=torch.float64, device=self.device)
        feats = self.extract_multiscale_features(raw)
        for scale, (lo, hi) in SCALE_RANGES.items():
            for feat in feats[scale]:
                vec[self.axis_of(f"{scale}::{feat}", lo, hi)] = self.amplitude
        return vec if dtype == torch.float64 else vec.to(dtype)

    def encode_multiscale_batch(
        self, texts: Sequence[str], dtype: torch.dtype = torch.float64
    ) -> torch.Tensor:
        rows = [self.encode_multiscale_text(t, dtype=torch.float64) for t in texts]
        if not rows:
            return torch.zeros((0, self.text_dim), dtype=dtype, device=self.device)
        return torch.stack(rows, dim=0).to(dtype)

    def active_axes(self, raw: str) -> Dict[str, List[int]]:
        """各尺度真实激活轴（供尺度消融 / 锁定质量审计；集合语义，零计数）。"""
        out: Dict[str, List[int]] = {name: [] for name in SCALE_RANGES}
        feats = self.extract_multiscale_features(raw)
        for scale, (lo, hi) in SCALE_RANGES.items():
            out[scale] = sorted({self.axis_of(f"{scale}::{f}", lo, hi) for f in feats[scale]})
        return out

    # ------------------------------------------------------------------ 码/脉冲
    def label_support(self, label: str, *, axes: int = 4, low: int = 0,
                      high: int = SCALE_RANGES["macro"][1]) -> List[Tuple[int, int]]:
        span = int(high - low)
        used: List[int] = []
        out: List[Tuple[int, int]] = []
        digest = self.digest(f"A::{label}")
        for slot in range(int(axes)):
            at = (2 * slot) % 14
            axis = int(low) + int.from_bytes(digest[at:at + 2], "big") % span
            while axis in used:
                axis = int(low) + (axis - int(low) + 1) % span
            used.append(axis)
            sign = 1 if ((digest[8 + (slot % 8)] >> (slot % 8)) & 1) else -1
            out.append((int(axis), int(sign)))
        return out

    def label_vector(
        self, label: str, *, axes: int = 4, amplitude: float = 48.0,
        low: int = 0, high: int = SCALE_RANGES["macro"][1],
        dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        vec = torch.zeros(self.text_dim, dtype=torch.float64, device=self.device)
        for axis, sign in self.label_support(label, axes=axes, low=low, high=high):
            vec[axis] = float(sign) * float(amplitude)
        return vec if dtype == torch.float64 else vec.to(dtype)

    def bus_pulse(
        self, query: str, *, axes: int = 3, amplitude: float = 64.0,
        dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        vec = torch.zeros(self.text_dim, dtype=torch.float64, device=self.device)
        lo, hi = BUS_RANGE
        span = int(hi - lo)
        used: List[int] = []
        digest = self.digest(f"Q::{query}")
        for slot in range(int(axes)):
            at = (2 * slot) % 14
            axis = int(lo) + int.from_bytes(digest[at:at + 2], "big") % span
            while axis in used:
                axis = int(lo) + (axis - int(lo) + 1) % span
            used.append(axis)
            sign = 1 if ((digest[8 + (slot % 8)] >> (slot % 8)) & 1) else -1
            vec[axis] = float(sign) * float(amplitude)
        return vec if dtype == torch.float64 else vec.to(dtype)

    def decode_label(
        self, delta: torch.Tensor, candidates: Sequence[str], *,
        axes: int = 4, amplitude: float = 48.0,
        low: int = 0, high: int = SCALE_RANGES["macro"][1], vacuum_tol: float = 1e-6,
    ) -> Dict[str, object]:
        vec = delta.to(torch.float64).reshape(self.text_dim)
        norm = float(vec.norm().item())
        if norm <= float(vacuum_tol):
            return {"decoded": "<VACUUM>", "err": float("inf"), "norm": 0.0, "is_vacuum": True}
        best, best_err = "<VACUUM>", float("inf")
        for cand in sorted({str(c) for c in candidates}):
            code = self.label_vector(cand, axes=axes, amplitude=amplitude, low=low, high=high)
            err = float((vec - code).norm().item())
            if err < best_err:
                best, best_err = cand, err
        return {"decoded": best, "err": best_err, "norm": norm, "is_vacuum": False}

    # ------------------------------------------------------------------ 文风签名
    def style_signature(
        self, features: Dict[str, List[str]], *, dim: int = 32,
        amplitude: float = 48.0, scales: Sequence[str] = ("meso", "macro"),
    ) -> torch.Tensor:
        r"""`meso+macro` 稳定文风特征 → `[dim]` 正向签名（供 `GravitationalKeyInverter`）。

        只用「虚词 / 句法框 / 句段节奏 / 标点形态」两个尺度，**绝不**使用 `micro` 的
        具体物象名词 —— 这正是 G6-3「文风与物象解耦」的可检验前提。
        """
        vec = torch.zeros(int(dim), dtype=torch.float64, device=self.device)
        for scale in scales:
            for feat in features.get(scale, []):
                vec[self.axis_of(f"STYLE::{scale}::{feat}", 0, int(dim))] = amplitude
        return vec

    def style_signature_of(self, raw: str, dim: int = 32) -> torch.Tensor:
        return self.style_signature(self.extract_multiscale_features(raw), dim=dim)


# ---------------------------------------------------------------------------- #
# 2. 真实语料世界流形 + 图册编译引擎（G6-1）
# ---------------------------------------------------------------------------- #
class RealCorpusManifoldEngine(SelfOrganizingWorldManifold):
    r"""真实公开 KG 上的世界流形引擎：**完全复用** M1 的坐标 / 观测 / 候选波包生成，
    只把编译端换成 `AtlasBlockLedger`（块对角稀疏）+ `TorusWavepacketAtlas`（精确图册）。

    维度按缺口 6 规格升级到 `D = 256`（内禀 `208` + 查询总线 `48`），零手工波包、
    零任务分维：候选原子全部由「圆集中度 / 双行为共现」自动提议，Group-L1 决定生死。
    """

    def __init__(
        self,
        dim: int = 256,
        intrinsic_dim: int = 208,
        device: str = "cpu",
        dense_cutoff: int = 128,
        kappa_intrinsic: float = KAPPA_LAW,
        kappa_query: float = 6.5,
        l1_group: float = 0.05,
        refit_ridge: float = 1e-10,
        self_contained: bool = False,
    ) -> None:
        codec = UnifiedWorldCodec(
            dim=int(dim),
            intrinsic_dim=int(intrinsic_dim),
            device=device,
            axes_per_behavior=2,
            behavior_amplitude=32,
            axes_per_query=3,
            query_amplitude=64.0,
            axes_per_answer=4,
            answer_amplitude=48.0,
        )
        super().__init__(
            codec=codec,
            dim=int(dim),
            eta=0.05,
            kappa_intrinsic=float(kappa_intrinsic),
            kappa_query=float(kappa_query),
            l1_group=float(l1_group),
            refit_ridge=float(refit_ridge),
            device=device,
        )
        self.dense_cutoff = int(dense_cutoff)
        self.self_contained = bool(self_contained)
        self.atlas_ledger: Optional[AtlasBlockLedger] = None
        self.atlas: Optional[TorusWavepacketAtlas] = None
        self.atlas_diag: Dict[str, object] = {}
        self.timings: Dict[str, float] = {}

    # ------------------------------------------------------------------ 账本
    def new_ledger(self, *, self_contained: Optional[bool] = None) -> AtlasBlockLedger:
        return AtlasBlockLedger(
            self.dim,
            num_oblique=self.num_oblique,
            eta=self.eta,
            l1_group=self.l1_group,
            ridge=1e-5,
            device=str(self.device),
            dense_cutoff=int(self.dense_cutoff),
            num_bins=8,
            leaf_size=16,
            max_depth=3,
            self_contained=bool(self.self_contained if self_contained is None else self_contained),
        )

    def compile_unified_field(
        self, facts: Sequence[Tuple[str, str, str]], entity_coords: Dict[str, torch.Tensor]
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        """M 步（图册版）：候选波包 → 块对角双路径求解 → 精确图册索引。"""
        facts = self.canonicalize_facts(facts)
        t0 = time.perf_counter()
        u, v = self.observations(facts, entity_coords)
        t1 = time.perf_counter()
        atoms = self.build_candidate_layer(facts, entity_coords)
        t2 = time.perf_counter()
        if self.atlas_ledger is None:
            self.atlas_ledger = self.new_ledger()
        self.atlas_ledger.mount("real", u, v, atoms)
        field, diag = self.atlas_ledger.compile(
            debiased_refit=True, refit_ridge=self.refit_ridge
        )
        t3 = time.perf_counter()
        self.ledger, self.field = self.atlas_ledger, field
        self.atlas = TorusWavepacketAtlas(
            field, num_bins=8, leaf_size=16, max_depth=3, device=str(self.device)
        )
        t4 = time.perf_counter()
        self.atlas_diag = dict(diag)
        self.timings = {
            "seconds_observations": t1 - t0,
            "seconds_candidates": t2 - t1,
            "seconds_solve": t3 - t2,
            "seconds_atlas": t4 - t3,
        }
        alive = list(diag.get("alive", []))
        comps = list(self.atlas_ledger.last_components)
        by_path: Dict[str, int] = {}
        for comp in comps:
            label = str(comp.get("path", "?"))
            by_path[label] = by_path.get(label, 0) + 1
        summary: Dict[str, object] = {
            "num_atoms": int(diag.get("num_atoms", 0)),
            "num_constraints": int(diag.get("num_constraints", 0)),
            "num_alive": int(sum(1 for flag in alive if flag)),
            "apoptosed": int(len(alive) - sum(1 for flag in alive if flag)),
            "rel_err": float(diag.get("rel_err", 0.0)),
            "max_component_rel_err": float(diag.get("max_component_rel_err", 0.0)),
            "num_components": int(diag.get("num_components", 0)),
            "max_component_atoms": int(diag.get("max_component_atoms", 0)),
            "cache_hits": int(diag.get("cache_hits", 0)),
            "recompiled_components": int(diag.get("recompiled_components", 0)),
            "sparse_nnz": int(diag.get("sparse_nnz", 0)),
            "density": float(diag.get("density", 0.0)),
            "components_by_path": dict(sorted(by_path.items())),
            "timings": dict(self.timings),
        }
        return field, summary

    # ------------------------------------------------------------------ 双轨推理
    def query_delta(self, h: torch.Tensor, *, compare_atlas: bool = True) -> Dict[str, object]:
        r"""`Δ = Φ(h)`：稠密逐行 vs 图册候选检索，同时返回 `max_abs_diff`（零假阴性）。"""
        layer = self.field
        if layer is None:
            raise RuntimeError("世界场尚未编译")
        h_t = h.to(torch.int8).to(self.device).reshape(-1, self.dim)
        dense = layer.forward(h_t).reshape(-1)
        atlas = self.atlas.forward(h_t).reshape(-1) if compare_atlas else dense
        return {
            "dense": dense,
            "atlas": atlas,
            "max_abs_diff": float((dense - atlas).abs().max().item()),
        }

    def predict_transductive(
        self, entity: str, relation: str, candidates: Sequence[str]
    ) -> Dict[str, object]:
        u = torus_add(
            self.entity_coords[entity].to(torch.int8).to(self.device),
            self.codec.query_pulse_int(relation).to(self.device),
        )
        out = self.query_delta(u)
        dec = self.codec.decode_answer(out["atlas"], relation, candidates)  # type: ignore[arg-type]
        dec["max_abs_diff"] = float(out["max_abs_diff"])  # type: ignore[arg-type]
        return dec

    def context_init(self, context_facts: Sequence[Tuple[str, str, str]]) -> torch.Tensor:
        r"""冷启动 `z_new^(0)`：`context_facts` 行为向量的整数叠加折叠（零查询、零梯度）。"""
        raw = torch.zeros(self.dim, dtype=torch.int32, device=self.device)
        for (_e, query, answer) in context_facts:
            raw = raw + self.codec.behavior_vector(str(query), str(answer)).to(torch.int32).to(
                self.device
            )
        return wrap_int8(raw)

    def predict_inductive_s3(
        self,
        context_facts: Sequence[Tuple[str, str, str]],
        query_relation: str,
        candidates: Sequence[str],
        *,
        refine: bool = False,
    ) -> Dict[str, object]:
        r"""S3 冷启动：**零重训、零重编译**；`refine=True` 在冻结场上跑引力势精炼。"""
        z0 = self.context_init(context_facts)
        out_z = z0
        relax: Dict[str, float] = {}
        if refine and context_facts and self.field is not None:
            pulses = torch.stack(
                [self.codec.query_pulse(str(q)) for (_e, q, _y) in context_facts], dim=0
            ).to(self.device)
            targets = torch.stack(
                [self.codec.answer_vector(str(q), str(y)) for (_e, q, y) in context_facts], dim=0
            ).to(self.device)
            res = self.relaxer.relax_entity(
                self.field, z0.to(torch.float64), pulses, targets, anneal=True, reg_stay=0.0
            )
            out_z = res["z_int8"].to(torch.int8)
            relax = {
                "energy_init": float(res["energy_init"]),
                "energy_final": float(res["energy_final"]),
                "displacement_norm": float(res["displacement_norm"]),
            }
        u = torus_add(
            out_z.to(torch.int8).to(self.device),
            self.codec.query_pulse_int(query_relation).to(self.device),
        )
        out = self.query_delta(u)
        dec = self.codec.decode_answer(out["atlas"], query_relation, candidates)  # type: ignore[arg-type]
        dec.update(relax)
        dec["delta_norm"] = float(out["atlas"].norm().item())  # type: ignore[union-attr]
        dec["max_abs_diff"] = float(out["max_abs_diff"])  # type: ignore[arg-type]
        return dec

    # ------------------------------------------------------------------ 版本/辟谣
    def version_semilattice_audit(
        self,
        facts: Sequence[Sequence[str]],
        entity_coords: Dict[str, torch.Tensor],
        domains: Sequence[str],
        *,
        self_contained: bool = True,
    ) -> Dict[str, object]:
        r"""增量挂载 / 卸载回滚 / 反序交换律（`AtlasBlockLedger(self_contained=True)`）。

        `self_contained=True` 是唯一可能实现「插入模块后未触及分量逐 bit 不变」的口径
        （发现 93）：每个分量只依赖自身约束与原子，与外部分量规模无关。
        """
        if len(domains) < 2:
            raise ValueError("至少需要两个领域模块")
        grouped = _group_facts_by_domain(facts, domains)
        payload: Dict[str, Tuple[torch.Tensor, torch.Tensor, TorusWavepacketLayer]] = {}
        for domain in domains:
            rows = self.canonicalize_facts(grouped[domain])
            u, v = self.observations(rows, entity_coords)
            payload[domain] = (u, v, self.build_candidate_layer(rows, entity_coords))
        d0, d1 = domains[0], domains[1]

        def _forward(field: TorusWavepacketLayer, u: torch.Tensor) -> torch.Tensor:
            return field.forward(u)

        led = self.new_ledger(self_contained=self_contained)
        led.mount(d0, *payload[d0])
        f0, diag0 = led.compile(debiased_refit=True, refit_ridge=self.refit_ridge)
        base0 = _forward(f0, payload[d0][0])
        led.mount(d1, *payload[d1])
        f01, diag01 = led.compile(debiased_refit=True, refit_ridge=self.refit_ridge)
        untouched_diff = float((_forward(f01, payload[d0][0]) - base0).abs().max().item())
        touched_gain = float(_forward(f01, payload[d1][0]).norm().item())
        led.unmount(d1)
        f0b, diag0b = led.compile(debiased_refit=True, refit_ridge=self.refit_ridge)
        rollback_diff = float((_forward(f0b, payload[d0][0]) - base0).abs().max().item())
        rev = self.new_ledger(self_contained=self_contained)
        rev.mount(d1, *payload[d1])
        rev.mount(d0, *payload[d0])
        fr, _diagr = rev.compile(debiased_refit=True, refit_ridge=self.refit_ridge)
        swap_diff = float(
            max(
                (_forward(fr, payload[d][0]) - _forward(f01, payload[d][0])).abs().max().item()
                for d in (d0, d1)
            )
        )
        return {
            "domains": [d0, d1],
            "self_contained": bool(self_contained),
            "untouched_component_max_abs_diff": untouched_diff,
            "unmount_rollback_max_abs_diff": rollback_diff,
            "reverse_order_max_abs_diff": swap_diff,
            "touched_component_delta_norm": touched_gain,
            "num_components_after_first_mount": int(diag0.get("num_components", 0)),
            "num_components_after_second_mount": int(diag01.get("num_components", 0)),
            "num_components_after_unmount": int(diag0b.get("num_components", 0)),
            "wall_seconds": float(diag01.get("wall_seconds", 0.0)),
        }


def _group_facts_by_domain(
    facts: Sequence[Sequence[str]], domains: Sequence[str]
) -> Dict[str, List[Tuple[str, str, str]]]:
    """按真实来源领域分桶（第 4 列 `domain` 由抓取脚本标注，零语义推断）。"""
    out: Dict[str, List[Tuple[str, str, str]]] = {d: [] for d in domains}
    for rec in facts:
        entity, relation, answer = str(rec[0]), str(rec[1]), str(rec[2])
        key = str(rec[3]) if len(rec) > 3 else str(domains[0])
        if key not in out:
            out[key] = []
        out[key].append((entity, relation, answer))
    return out


class AtlasVersionedGraph(VersionedKnowledgeGraph):
    r"""以 `AtlasBlockLedger` 为存储引擎的版本化知识半格（G6-1 版本/辟谣部分）。

    复用 M1 `VersionedKnowledgeGraph` 的**全部**语义（`commit_module` 幂等提交、
    `revert_module` 无损卸载、`_support_stats` 外部支撑、`_cross_graph_conflict`
    跨图不可约残差），只把三处编译器换成图册块对角版（否则 `D=256` 的真实长尾图
    会在稠密 `[N, 2M]` 路径上直接爆内存）。
    """

    def __init__(
        self,
        manifold: RealCorpusManifoldEngine,
        *,
        dense_cutoff: int = 128,
        self_contained: bool = True,
        refit_ridge: float = 1e-12,
    ) -> None:
        super().__init__(manifold)
        self.engine = manifold
        self.self_contained = bool(self_contained)
        self.refit_ridge = float(refit_ridge)
        self.ledger = manifold.new_ledger(self_contained=self.self_contained)

    def _new_ledger(self) -> AtlasBlockLedger:
        return self.engine.new_ledger(self_contained=self.self_contained)

    def _compile_subset(
        self, facts: Sequence[Tuple[str, str, str]]
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        facts = self.manifold.canonicalize_facts(facts)
        temp = self._new_ledger()
        if facts:
            u, v = self.manifold.observations(facts, self.entity_coords)
            atoms = self.manifold.build_candidate_layer(facts, self.entity_coords)
            temp.mount("subset", u, v, atoms)
        return temp.compile(debiased_refit=True, refit_ridge=self.refit_ridge)

    def _compile_excluding(
        self, drop_chunks: Sequence[str]
    ) -> Tuple[TorusWavepacketLayer, List[str]]:
        drop = set(str(c) for c in drop_chunks)
        keep = [c for c in sorted(self.chunks.keys()) if c not in drop]
        temp = self._new_ledger()
        for chunk_id in keep:
            u, v = self.ledger.chunks[chunk_id]
            temp.mount(chunk_id, u, v, self.ledger.chunk_atoms[chunk_id])
        field, _diag = temp.compile(debiased_refit=True, refit_ridge=self.refit_ridge)
        return field, keep

    # ------------------------------------------------------------------ 辟谣审计
    def cross_graph_audit(
        self, suspicious: Sequence[str], control: Sequence[str]
    ) -> Dict[str, object]:
        r"""**零阈值辟谣**：可疑包 vs 正交真领域包，各自「移出主世界后主世界要付的代价」。

        两个物理量（都由几何给出，无任何人为阈值）：

        * `external_support_ratio`：把本包事实放到「不含本包的主世界场」上，方向一致比率；
        * `cross_graph_conflict_energy`：对**主世界已认识**的实体，把它的既有陈述与这条
          候选事实一起放进冻结场退火松弛，取该候选事实自己的不可约残差
          （伪事实被既有陈述锁死 ⇒ 只能停在 `‖v‖²` 量级；真知识松弛后 ~0）。
        """
        out: Dict[str, object] = {}
        for label, names in (("suspicious", list(suspicious)), ("control", list(control))):
            facts = self._facts_of_modules(names)
            drop: List[str] = []
            for name in names:
                drop.extend(self.chunk_ids_of(str(name), sorted(self.chunks.keys())))
            field_out, kept = self._compile_excluding(drop)
            support = self._support_stats(field_out, facts)
            rest: List[Tuple[str, str, str]] = []
            for chunk_id in kept:
                rest.extend(self.chunks[chunk_id]["facts"])  # type: ignore[arg-type]
            conflict = self._cross_graph_conflict(
                field_out, facts, self.manifold.canonicalize_facts(rest)
            )
            out[label] = {
                "modules": names,
                "num_facts": int(len(facts)),
                "external_support_ratio": float(support["external_support_ratio"]),
                "island_vacuum_ratio": float(support["island_vacuum_ratio"]),
                "mean_contradiction_energy": float(support["mean_contradiction_energy"]),
                "cross_graph_conflict_energy": float(conflict["cross_graph_conflict_energy"]),
                "num_known_entities": int(conflict["num_known_entities"]),
            }
        hoax = float(out["suspicious"]["cross_graph_conflict_energy"])  # type: ignore[index]
        ctrl = float(out["control"]["cross_graph_conflict_energy"])  # type: ignore[index]
        out["separation_ratio"] = float(hoax / max(1e-12, ctrl))
        out["control_misjudged"] = bool(ctrl > max(1e-9, 0.05 * hoax))
        return out


# ---------------------------------------------------------------------------- #
# 3. 通用多尺度特征捕捉器（G6-2 / G6-3 / G6-4）
# ---------------------------------------------------------------------------- #
class MultiScaleFeatureCatcher:
    r"""**单一候选池** + Group-L1 尺度竞争（零手工词表、零任务分维）。

    候选提议全部是「集合谓词」，不是加权打分（绝不把任何计数乘进路由分数）：

    * `micro` 单篇候选：单文档 `micro` 活跃轴确定性取前 `axes_per_atom` 根；
    * `meso`/`macro` 跨篇共享候选：类内 **在 ≥2 篇不同作品中共同活跃** 且 **所有其它类为 0**
      的轴（布尔谓词，`DF_c ≥ 2 ∧ DF_other == 0`）按 `blake2b` 定序切成 `axes_per_atom` 根一组；
    * `mixed` 组合候选：`meso` 与 `macro` 的共享轴合并后重新切组（真正的跨尺度组合）；
    * 每个候选同时给出紧聚焦 `κ_tight = 10.5` 与容错聚焦 `κ_loose = 5.5` 两个版本，
      交由 Group-L1 自主裁决谁存活、谁精确凋亡到 `0.0`。
    """

    def __init__(
        self,
        codec: Optional[OpenUTF8MultiScaleCodec] = None,
        *,
        device: str = "cpu",
        kappa_tight: float = 10.5,
        kappa_loose: float = 5.5,
        kappa_query: float = 6.5,
        axes_per_atom: int = 4,
        max_atoms_per_group: int = 16,
        l1_group: float = 0.05,
        refit_ridge: float = 1e-10,
        dense_cutoff: int = 128,
    ) -> None:
        self.codec = codec if codec is not None else OpenUTF8MultiScaleCodec(device=device)
        self.device = torch.device(device)
        self.dim = int(self.codec.text_dim)
        self.kappa_tight = float(kappa_tight)
        self.kappa_loose = float(kappa_loose)
        self.kappa_query = float(kappa_query)
        self.axes_per_atom = int(max(1, axes_per_atom))
        self.max_atoms_per_group = int(max(1, max_atoms_per_group))
        self.l1_group = float(l1_group)
        self.refit_ridge = float(refit_ridge)
        self.dense_cutoff = int(dense_cutoff)
        self.field: Optional[TorusWavepacketLayer] = None
        self.ledger: Optional[AtlasBlockLedger] = None
        self.atlas: Optional[TorusWavepacketAtlas] = None
        self.atom_scale_label: List[str] = []
        self.diag: Dict[str, object] = {}

    # ------------------------------------------------------------------ 编码
    def encode_docs(self, texts: Sequence[str]) -> torch.Tensor:
        return self.codec.encode_multiscale_batch(texts, dtype=torch.float64)

    def _axis_sets(self, texts: Sequence[str]) -> Dict[str, List[set]]:
        out: Dict[str, List[set]] = {name: [] for name in SCALE_RANGES}
        for text in texts:
            active = self.codec.active_axes(text)
            for name in SCALE_RANGES:
                out[name].append(set(int(a) for a in active[name]))
        return out

    # ------------------------------------------------------------------ 候选
    def _shared_axes_by_class(
        self, axis_sets: Sequence[set], labels: Sequence[str], *, min_docs: int = 2
    ) -> Dict[str, List[int]]:
        r"""类内共享轴：`DF_c(axis) >= min_docs` 且其它类 `DF(axis) == 0`（布尔谓词）。"""
        label_list = sorted(set(str(x) for x in labels))
        doc_of: Dict[str, List[int]] = {lab: [] for lab in label_list}
        for idx, lab in enumerate(labels):
            doc_of[str(lab)].append(idx)
        per_class: Dict[str, List[int]] = {}
        for lab in label_list:
            own = doc_of[lab]
            other = [i for i in range(len(labels)) if i not in set(own)]
            kept: List[int] = []
            candidates = set()
            for i in own:
                candidates |= axis_sets[i]
            for axis in candidates:
                hits = sum(1 for i in own if axis in axis_sets[i])
                if hits < int(min_docs):
                    continue
                if any(axis in axis_sets[i] for i in other):
                    continue
                kept.append(int(axis))
            per_class[lab] = sorted(kept, key=lambda a: self.codec.digest(f"AX::{lab}::{a}"))
        return per_class

    def _atoms_from_axes(
        self, axes: Sequence[int], *, kappa: float, tag: str
    ) -> List[Dict[str, object]]:
        chunks: List[Dict[str, object]] = []
        step = self.axes_per_atom
        for start in range(0, len(axes), step):
            group = list(axes[start:start + step])
            if len(group) < 2:
                continue
            centers = {int(a): self.codec.amplitude for a in group}
            chunks.append({"centers": centers, "kappas": {int(a): kappa for a in group},
                           "tag": f"{tag}|{kappa}"})
            if len(chunks) >= self.max_atoms_per_group:
                break
        return chunks

    def _build_candidate_pool(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        *,
        scales: Sequence[str],
        min_docs: int = 2,
    ) -> List[Dict[str, object]]:
        axis_sets = self._axis_sets(texts)
        specs: List[Dict[str, object]] = []
        if "micro" in scales:
            seen: set = set()
            for text in texts:
                pick = sorted(
                    self.codec.active_axes(text)["micro"],
                    key=lambda a: self.codec.digest(f"M::{a}"),
                )[: self.axes_per_atom]
                if len(pick) < 2 or tuple(pick) in seen:
                    continue
                seen.add(tuple(pick))
                specs.append({
                    "centers": {int(a): self.codec.amplitude for a in pick},
                    "kappas": {int(a): self.kappa_tight for a in pick},
                    "tag": f"micro/doc|{self.kappa_tight}",
                })
        groups: List[List[str]] = []
        if "meso" in scales:
            groups.append(["meso"])
        if "macro" in scales:
            groups.append(["macro"])
        if "meso" in scales and "macro" in scales:
            groups.append(["meso", "macro"])
        for group in groups:
            merged = [set() for _ in texts]
            for scale in group:
                for i, axes in enumerate(axis_sets[scale]):
                    merged[i] |= axes
            shared = self._shared_axes_by_class(merged, labels, min_docs=min_docs)
            for lab in sorted(shared):
                for kappa in (self.kappa_tight, self.kappa_loose):
                    specs.extend(
                        self._atoms_from_axes(
                            shared[lab], kappa=kappa, tag="+".join(group) + f"::{lab}"
                        )
                    )
        return specs

    def _layer_from_specs(self, specs: Sequence[Dict[str, object]]) -> TorusWavepacketLayer:
        m = len(specs)
        centers = torch.zeros((m, self.dim), dtype=torch.float64)
        kappa = torch.zeros((m, self.dim), dtype=torch.float64)
        for i, spec in enumerate(specs):
            for axis, value in spec["centers"].items():  # type: ignore[union-attr]
                centers[i, int(axis)] = float(value)
            for axis, value in spec["kappas"].items():  # type: ignore[union-attr]
                kappa[i, int(axis)] = float(value)
        return build_layer_from_rows(
            centers, kappa, dim=self.dim, eta=0.05, device=str(self.device)
        )

    # ------------------------------------------------------------------ 编译
    def fit(
        self,
        docs: Sequence[Tuple[str, str]],
        *,
        format_docs: Sequence[Tuple[str, str]] = (),
        scales: Sequence[str] = ("micro", "meso", "macro"),
        query: str = "author",
        format_query: str = "format",
        min_docs: int = 2,
    ) -> Dict[str, object]:
        texts = [str(t) for (t, _l) in docs]
        labels = [str(l) for (_t, l) in docs]
        specs = self._build_candidate_pool(texts, labels, scales=scales, min_docs=min_docs)
        z = self.encode_docs(texts)
        pulse = self.codec.bus_pulse(query).to(torch.int32)
        u_rows = [torus_add(z[i].to(torch.int8), pulse) for i in range(len(texts))]
        v_rows = [self.codec.label_vector(lab) for lab in labels]
        if format_docs:
            f_texts = [str(r) for (r, _f) in format_docs]
            f_labels = [str(f) for (_r, f) in format_docs]
            specs.extend(self._build_candidate_pool(
                f_texts, f_labels, scales=("macro",), min_docs=min_docs
            ))
            fz = self.encode_docs(f_texts)
            fpulse = self.codec.bus_pulse(format_query).to(torch.int32)
            u_rows.extend(torus_add(fz[i].to(torch.int8), fpulse) for i in range(len(f_texts)))
            v_rows.extend(self.codec.label_vector(f"FMT::{lab}") for lab in f_labels)
        self.atom_scale_label = [str(s["tag"]) for s in specs]
        u = torch.stack(u_rows, dim=0)
        v = torch.stack(v_rows, dim=0)
        atoms = self._layer_from_specs(specs)
        ledger = AtlasBlockLedger(
            self.dim,
            num_oblique=0,
            eta=0.05,
            l1_group=self.l1_group,
            ridge=1e-5,
            device=str(self.device),
            dense_cutoff=self.dense_cutoff,
            self_contained=False,
        )
        ledger.mount("text", u, v, atoms)
        field, diag = ledger.compile(debiased_refit=True, refit_ridge=self.refit_ridge)
        self.ledger, self.field = ledger, field
        self.atlas = TorusWavepacketAtlas(
            field, num_bins=8, leaf_size=16, max_depth=3, device=str(self.device)
        )
        self.diag = dict(diag)
        stats = self.apoptosis_stats()
        stats.update({
            "num_atoms": int(diag.get("num_atoms", 0)),
            "num_constraints": int(diag.get("num_constraints", 0)),
            "rel_err": float(diag.get("rel_err", 0.0)),
            "num_components": int(diag.get("num_components", 0)),
            "max_component_atoms": int(diag.get("max_component_atoms", 0)),
            "wall_seconds": float(diag.get("wall_seconds", 0.0)),
            "scales_requested": list(scales),
            "scale_mass": self.scale_mass(),
        })
        return stats

    def apoptosis_stats(self) -> Dict[str, object]:
        r"""精确凋亡统计：`atom_norms_exact == 0.0` 的原子数 / 比例（零阈值）与逐标签存活表。"""
        norms = [float(x) for x in self.diag.get("atom_norms_exact", [])]
        alive = [bool(x) for x in self.diag.get("alive", [])]
        exact_zero = int(sum(1 for x in norms if x == 0.0))
        total = int(len(norms))
        by_tag: Dict[str, List[int]] = {}
        for idx, tag in enumerate(self.atom_scale_label):
            entry = by_tag.setdefault(tag, [0, 0])
            entry[0] += 1
            if idx < len(alive) and alive[idx]:
                entry[1] += 1
        return {
            "num_atoms_total": total,
            "num_atoms_exact_zero": exact_zero,
            "apoptosis_ratio": float(exact_zero) / float(max(1, total)),
            "num_alive": int(sum(1 for x in alive if x)),
            "atom_tags": dict(sorted((k, tuple(v)) for k, v in by_tag.items())),
        }

    def scale_mass(self) -> Dict[str, float]:
        r"""存活波包的**有效锁定质量**按尺度区拆解（G6-3 审计）。

        口径（zeta 修正）：`Φ(h) = [real, imag]`（`features()` 见 `wavepacket_layer.py`），
        所以 `weights` 是 `[2m, D]`，前 `m` 行是 `cos` 分量、后 `m` 行是 `sin` 分量
        （`omega=0` 时后者恒 0）。锁定质量定义为

            `mass(m) = Σ_d |W^{real}_{m,d}|`，再按原子自己的尺度标签（`atom_scale_label`）汇总。

        旧实现按 `|W_{m,d}|·1[κ_{m,d}>0]`（同一下标 d 上取交集）求和，实测恒为 **0**
        （见 `workspace/logs/z_diag2.txt → D2: per_dim sum=0.000000`）：输出维 `d` 与原子
        锚定维 `d` 之间没有任何几何联系，该指标在结构上无意义。这里改按**原子尺度标签**
        汇总，指标才等于它声称的「哪个尺度的波包锁住了多少质量」。
        """
        layer = self.field
        if layer is None:
            return {}
        m = int(layer.num_packets)
        if m <= 0:
            return {}
        real_part = layer.weights[:m].abs()  # 只取 cos 分量（`Φ` 的前 m 列）
        per_atom = real_part.sum(dim=1)
        tags = list(getattr(self, "atom_scale_label", []))
        out: Dict[str, float] = {"micro": 0.0, "meso": 0.0, "macro": 0.0, "bus": 0.0}
        for i in range(m):
            tag = str(tags[i]) if i < len(tags) else ""
            if "meso" in tag:
                out["meso"] += float(per_atom[i].item())
            elif "macro" in tag:
                out["macro"] += float(per_atom[i].item())
            elif "micro" in tag:
                out["micro"] += float(per_atom[i].item())
            else:
                out["bus"] += float(per_atom[i].item())
        total = float(sum(out.values()))
        out["total"] = total
        out["style_ratio"] = float(out["meso"] + out["macro"]) / max(1e-12, total)
        out["micro_ratio"] = float(out["micro"]) / max(1e-12, total)
        return out

    # ------------------------------------------------------------------ 推理
    def query_delta(self, h: torch.Tensor) -> Dict[str, object]:
        layer = self.field
        if layer is None:
            raise RuntimeError("多尺度场尚未编译")
        h_t = h.to(torch.int8).to(self.device).reshape(-1, self.dim)
        dense = layer.forward(h_t)
        atlas = self.atlas.forward(h_t) if self.atlas is not None else dense
        return {
            "dense": dense,
            "atlas": atlas,
            "max_abs_diff": float((dense - atlas).abs().max().item()),
        }

    def predict(
        self, texts: Sequence[str], candidates: Sequence[str], *, query: str = "author"
    ) -> Dict[str, object]:
        z = self.encode_docs(texts)
        pulse = self.codec.bus_pulse(query).to(torch.int32)
        u = torch.stack([torus_add(z[i].to(torch.int8), pulse) for i in range(len(texts))], dim=0)
        out = self.query_delta(u)
        atlas = out["atlas"]
        decoded = [
            str(self.codec.decode_label(atlas[i], candidates)["decoded"])  # type: ignore[index]
            for i in range(len(texts))
        ]
        return {"decoded": decoded, "deltas": atlas, "max_abs_diff": out["max_abs_diff"]}


# ---------------------------------------------------------------------------- #
# 4. 双向 Key <-> Value 引力反演器（G6-3）
# ---------------------------------------------------------------------------- #
class GravitationalKeyInverter:
    r"""**只编译正向场**的双向 Key<->Value 引力反演器（零反向样本、零反向分类器）。

    输入空间 = 作者内禀坐标（`entity_dim`）+ 只读查询总线（`bus_dim`），**绝无任何文本
    特征轴**：真实文本只出现在「观测签名 `v_obs` / 目标签名 `v_style(a)`」这一侧。
    测试时从中立原点 `z^(0) = 0` 出发最小化

        `E(z) = ||Phi_fwd(z + q_style) - v_obs||^2`

    收敛后直接用 `Phi_fwd(z* + q_name)` 读出作者姓名 —— 这就是 Value->Key 的引力反演：
    反向识别能力完全来自**正向场本身的势阱几何**。
    """

    def __init__(
        self,
        style_codec: Optional[OpenUTF8MultiScaleCodec] = None,
        *,
        entity_dim: int = 32,
        bus_dim: int = 16,
        style_dim: int = 32,
        device: str = "cpu",
        coord_spacing: float = 64.0,
        kappa_intrinsic: float = KAPPA_LAW,
        kappa_query: float = 6.5,
        refit_ridge: float = 1e-10,
        self_contained: bool = True,
        l1_group: float = 0.05,
    ) -> None:
        self.style_codec = (
            style_codec if style_codec is not None else OpenUTF8MultiScaleCodec(device=device)
        )
        self.entity_dim = int(entity_dim)
        self.bus_dim = int(bus_dim)
        self.dim = self.entity_dim + self.bus_dim
        self.style_dim = int(style_dim)
        if self.style_dim > self.entity_dim:
            raise ValueError("style_dim 必须 <= entity_dim（文风签名必须落在内禀区）")
        if self.dim >= TEXT_DIM:
            raise ValueError("反演器输入维度必须远小于文本维度（确保无文本输入轴）")
        self.coord_spacing = float(coord_spacing)
        self.kappa_intrinsic = float(kappa_intrinsic)
        self.kappa_query = float(kappa_query)
        self.refit_ridge = float(refit_ridge)
        self.self_contained = bool(self_contained)
        self.l1_group = float(l1_group)
        self.device = torch.device(device)
        self.codec = UnifiedWorldCodec(
            dim=self.dim,
            intrinsic_dim=self.entity_dim,
            device=device,
            axes_per_behavior=2,
            behavior_amplitude=32,
            axes_per_query=3,
            query_amplitude=64.0,
            axes_per_answer=4,
            answer_amplitude=48.0,
        )
        self.free_mask = torch.zeros(self.dim, dtype=torch.bool, device=self.device)
        self.free_mask[: self.entity_dim] = True
        self.relaxer = AnnealedGravityRelaxer(
            dim=self.dim, free_mask=self.free_mask, device=device
        )
        self.authors: List[str] = []
        self.author_coords: Dict[str, torch.Tensor] = {}
        self.style_targets: Dict[str, torch.Tensor] = {}
        self.field: Optional[TorusWavepacketLayer] = None
        self.ledger: Optional[AtlasBlockLedger] = None
        self.diag: Dict[str, object] = {}

    # ------------------------------------------------------------------ 坐标
    def author_coord(self, index: int) -> torch.Tensor:
        r"""确定性铺开：`dim0` 上间隔 64（`Delta=64 => q = kappa*sin^2(pi/4) = 4.85 > ln(1/eta)`，
        严格真空），每 4 位换一行（`dim1`）—— 零随机、零碰撞。"""
        if index < 0 or index >= 16:
            raise ValueError("作者坐标格点最多 16 位")
        z = torch.zeros(self.dim, dtype=torch.int8, device=self.device)
        z[0] = int(-96 + int(self.coord_spacing) * (index % 4))
        z[1] = int(-96 + int(self.coord_spacing) * (index // 4))
        return z

    def stable_features(self, texts: Sequence[str], *, min_docs: int = 2) -> Dict[str, List[str]]:
        r"""跨作品**稳定**文风特征：`meso/macro` 尺度上出现在 `>= min_docs` 篇作品里的特征。

        这里 `min_docs` 是**布尔存在性谓词**（跨作品是否共同出现），不是加权计数：
        任何频次数字都不进入签名向量的幅度（幅度恒为 `+48`）。
        """
        per_text = [self.style_codec.extract_multiscale_features(str(t)) for t in texts]
        out: Dict[str, List[str]] = {}
        for scale in ("meso", "macro"):
            df: Dict[str, int] = {}
            for feats in per_text:
                for feat in set(feats[scale]):
                    df[feat] = df.get(feat, 0) + 1
            out[scale] = sorted(k for (k, v) in df.items() if int(v) >= int(min_docs))
        return out

    def style_target(self, texts: Sequence[str], *, min_docs: int = 2) -> torch.Tensor:
        feats = self.stable_features(texts, min_docs=min_docs)
        vec = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        vec[: self.style_dim] = self.style_codec.style_signature(feats, dim=self.style_dim)
        return vec

    def observe(self, text: str) -> torch.Tensor:
        r"""测试选段的观测文风签名 `v_obs(T)`（同一编码器、同一哈希、绝不看作者名）。"""
        feats = self.style_codec.extract_multiscale_features(str(text))
        vec = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        vec[: self.style_dim] = self.style_codec.style_signature(feats, dim=self.style_dim)
        return vec

    def name_target(self, author: str) -> torch.Tensor:
        return self.codec.answer_vector("name", str(author))

    # ------------------------------------------------------------------ 正向编译
    def fit(
        self, train_texts: Dict[str, Sequence[str]], *, min_docs: int = 2
    ) -> Dict[str, object]:
        r"""只编译**正向事实**：`(z_a + q_style) -> v_style(a)` 与 `(z_a + q_name) -> v_name(a)`。"""
        self.authors = sorted(str(a) for a in train_texts)
        self.author_coords = {}
        self.style_targets = {}
        specs: List[Dict[str, object]] = []
        for index, author in enumerate(self.authors):
            z = self.author_coord(index)
            self.author_coords[author] = z
            self.style_targets[author] = self.style_target(train_texts[author], min_docs=min_docs)
            for query in ("style", "name"):
                h = torus_add(z, self.codec.query_pulse_int(query).to(self.device))
                center: Dict[int, float] = {}
                kappa: Dict[int, float] = {}
                for dim in torch.nonzero(h != 0).reshape(-1).tolist():
                    center[int(dim)] = float(int(h[int(dim)]))
                    kappa[int(dim)] = (
                        self.kappa_intrinsic if int(dim) < self.entity_dim else self.kappa_query
                    )
                specs.append({"centers": center, "kappas": kappa, "tag": f"{author}::{query}"})
        u_rows: List[torch.Tensor] = []
        v_rows: List[torch.Tensor] = []
        for author in self.authors:
            z = self.author_coords[author]
            u_rows.append(torus_add(z, self.codec.query_pulse_int("style").to(self.device)))
            v_rows.append(self.style_targets[author])
            u_rows.append(torus_add(z, self.codec.query_pulse_int("name").to(self.device)))
            v_rows.append(self.name_target(author))
        u = torch.stack(u_rows, dim=0)
        v = torch.stack(v_rows, dim=0)
        ledger = AtlasBlockLedger(
            self.dim,
            num_oblique=0,
            eta=0.05,
            l1_group=self.l1_group,
            ridge=1e-5,
            device=str(self.device),
            dense_cutoff=128,
            self_contained=self.self_contained,
        )
        ledger.mount("forward", u, v, self._layer_from_specs(specs))
        field, diag = ledger.compile(debiased_refit=True, refit_ridge=self.refit_ridge)
        self.ledger, self.field, self.diag = ledger, field, dict(diag)
        alive = [bool(x) for x in diag.get("alive", [])]
        return {
            "num_authors": len(self.authors),
            "num_atoms": int(diag.get("num_atoms", 0)),
            "num_alive": int(sum(1 for x in alive if x)),
            "rel_err": float(diag.get("rel_err", 0.0)),
            "max_component_rel_err": float(diag.get("max_component_rel_err", 0.0)),
            "num_components": int(diag.get("num_components", 0)),
            "input_breakdown": self.input_breakdown(),
        }

    def _layer_from_specs(self, specs: Sequence[Dict[str, object]]) -> TorusWavepacketLayer:
        m = len(specs)
        centers = torch.zeros((m, self.dim), dtype=torch.float64)
        kappa = torch.zeros((m, self.dim), dtype=torch.float64)
        for i, spec in enumerate(specs):
            for axis, value in spec["centers"].items():  # type: ignore[union-attr]
                centers[i, int(axis)] = float(value)
            for axis, value in spec["kappas"].items():  # type: ignore[union-attr]
                kappa[i, int(axis)] = float(value)
        return build_layer_from_rows(
            centers, kappa, dim=self.dim, eta=0.05, device=str(self.device)
        )

    def input_breakdown(self) -> Dict[str, object]:
        r"""反作弊：正向场的输入轴**只**含作者内禀坐标 + 查询总线（零文本特征轴）。"""
        return {
            "field_dim": self.dim,
            "entity_dims": [0, self.entity_dim - 1],
            "bus_dims": [self.entity_dim, self.dim - 1],
            "text_feature_axes_in_input": 0,
            "text_dim_outside": TEXT_DIM,
            "style_signature_dims": [0, self.style_dim - 1],
        }

    # ------------------------------------------------------------------ 引力反演
    def invert(
        self, obs: torch.Tensor, *, anneal: bool = True, z_init: Optional[torch.Tensor] = None
    ) -> Dict[str, object]:
        r"""`min_z ||Phi_fwd(z + q_style) - v_obs||^2`（冻结场退火下降）→ `Phi_fwd(z* + q_name)` 读出姓名。"""
        layer = self.field
        if layer is None:
            raise RuntimeError("正向场尚未编译")
        z0 = (
            torch.zeros(self.dim, dtype=torch.float64, device=self.device)
            if z_init is None
            else z_init.to(torch.float64).to(self.device).reshape(self.dim)
        )
        pulse_style = self.codec.query_pulse("style").reshape(1, self.dim)
        target = obs.to(torch.float64).to(self.device).reshape(1, self.dim)
        res = self.relaxer.relax_entity(
            layer, z0, pulse_style, target, anneal=bool(anneal), reg_stay=0.0
        )
        z_star = res["z_int8"].to(torch.int8).to(self.device)
        name_delta = layer.forward(
            torus_add(z_star, self.codec.query_pulse_int("name").to(self.device))
        ).reshape(-1)
        dec = self.codec.decode_answer(name_delta, "name", self.authors)
        diffs = {
            author: float(
                smooth_torus_diff(
                    z_star.to(torch.float64), self.author_coords[author].to(torch.float64)
                ).norm().item()
            )
            for author in self.authors
        }
        return {
            "decoded": str(dec["decoded"]),
            "decode_err": float(dec["err"]),
            "decoded_norm": float(dec["norm"]),
            "energy_init": float(res["energy_init"]),
            "energy_final": float(res["energy_final"]),
            "energy_ratio": float(res["energy_final"]) / max(1e-12, float(res["energy_init"])),
            "stage_energies": [float(x) for x in res["stage_energies"]],
            "displacement_norm": float(res["displacement_norm"]),
            "coord_distances": diffs,
            "nearest_coord_author": min(sorted(diffs), key=lambda a: diffs[a]) if diffs else "",
            "z_star": [int(x) for x in z_star.reshape(-1).tolist()],
        }












