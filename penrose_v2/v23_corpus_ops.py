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
TEXT_DIM = 2048          # zeta-fix Z-2a：2048 维文本环面（纯硬件尺度总线划分，零任务语义）
TEXT_AMPLITUDE = 48.0
SCALE_RANGES: Dict[str, Tuple[int, int]] = {
    "micro": (0, 768),       # 仅相邻字符 2-gram（c2）：~180 条/200 字 ⇒ 占桶 ~21%，不再饱和
    "meso": (768, 1664),     # 纯句法边界与局部结构框架（pa/pb/pc/cs/ce）⇒ 占桶 ~8%–10%
    "macro": (1664, 1984),   # 局部子句长度分桶 + 节奏转移 + 标点共现 + 无解析结构外壳 shell:*
}
BUS_RANGE: Tuple[int, int] = (1984, 2048)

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
        self.free_mask[SCALE_RANGES["micro"][0]:BUS_RANGE[0]] = True  # micro+meso+macro 可塑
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
        r"""`micro`：**只有**相邻字符 2-gram（两侧都非空白，绝不跨句拼接）。

        Z-2a：去掉单字 `c1` —— 100+ 个通用单字会把 `micro` 桶刷满（占桶率 > 65%），
        饱和之后「存在性」不再携带任何局部物象信息；`c2` 每 200 字仅 ~180 条，
        落在 768 维里占桶 ~21%，且完整保留局部词元/具体物象双字词。
        """
        chars = [ch for ch in raw if not ch.isspace()]
        feats = {f"c2:{chars[i]}{chars[i + 1]}" for i in range(len(chars) - 1)}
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
        r"""`meso`：**纯通用句法边界与局部结构框架**（零作者词表、零外验解析）。

        Z-2a 重构（原 `c3 + 跳字 2-gram` 会把 384 维单极桶刷到 100% 占满 ⇒ `meso` 候选原子被杀成 0）：

        * `pa: (punct, next_1)` / `pb: (prev_1, punct)` / `pc: (punct, next_2)` —— 标点邻接框；
        * `cs: (clause_start_2gram)` / `ce: (clause_end_2gram)` —— 子句起止双字框：按
          `_CLAUSE_MARKS` 切出局部中文子句后**只取首尾两字**，精准捕捉句首转折/句尾语气助词，
          绝不碰句中具体物象名词（这正是「文风与物象解耦」的可检验前提）。

        每段 ~60–100 条 `meso` 特征落在 896 维里占桶 ~8%–10%，彻底消除饱和坍塌。
        """
        feats: set = set()
        for sentence in cls._sentences(raw):
            chars = [ch for ch in sentence if not ch.isspace()]
            for i, ch in enumerate(chars):
                if ch in _CLAUSE_MARKS:
                    if i + 1 < len(chars):
                        feats.add(f"pa:{ch}{chars[i + 1]}")
                        feats.add("pc:" + ch + "".join(chars[i + 1:i + 3]))
                    if i - 1 >= 0:
                        feats.add(f"pb:{chars[i - 1]}{ch}")
            clause: List[str] = []
            for ch in chars + ["\u3002"]:
                if ch in _CLAUSE_MARKS or ch == "\u3002":
                    body = [c for c in clause if is_cjk(c)]
                    if len(body) >= 2:
                        feats.add("cs:" + "".join(body[:2]))
                        feats.add("ce:" + "".join(body[-2:]))
                    clause = []
                    continue
                clause.append(ch)
        return sorted(feats)

    @staticmethod
    def _shell_features(raw: str) -> List[str]:
        r"""**无解析**结构外壳特征：只看局部窗口里是否出现成对包裹符 / 属性赋值形态。

        绝不调用 `json.loads` / `xml.etree` / 正则：只做字符串包含与括号深度计数。
        """
        feats: set = set()
        if "{" in raw and "}" in raw:
            feats.add("shell:brace_pair")
        if '":' in raw:
            feats.add("shell:quote_colon")
        if '",' in raw:
            feats.add("shell:quote_comma")
        if "</" in raw and ">" in raw:
            feats.add("shell:close_tag")
        if "<" in raw and "=" in raw and '"' in raw:
            feats.add("shell:attr_eq")
        if "<![CDATA[" in raw:
            feats.add("shell:cdata")
        if raw.lstrip().startswith("{"):
            feats.add("shell:outer_brace")
        if raw.lstrip().startswith("<"):
            feats.add("shell:outer_tag")
        depth = 0
        peak = 0
        for ch in raw:
            if ch == "{":
                depth += 1
                peak = max(peak, depth)
            elif ch == "}":
                depth = max(0, depth - 1)
        if peak == 1:
            feats.add("shell:brace_depth_1")
        elif peak >= 2:
            feats.add("shell:brace_depth_2plus")
        num_lt = sum(1 for ch in raw if ch == "<")
        if num_lt >= 2:
            feats.add("shell:multi_tag")
        elif num_lt == 1:
            feats.add("shell:single_lt")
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

    def simhash_signature(
        self,
        features: Dict[str, List[str]],
        *,
        dim: int = 64,
        amplitude: float = 48.0,
        scales: Sequence[str] = ("meso", "macro"),
    ) -> torch.Tensor:
        r"""**SimHash `±48` 符号桶**（Z-2b：取代「存在即 +48」的单极桶，彻底消除饱和坍塌）。

        为什么旧口径必然坍缩（发现 102）：`meso+macro` 特征在 ~300 字文本上有 10³ 量级，
        而单极桶只有 32–64 个格点且「存在 ⇒ `+48`」，一旦桶占满率 > 90%，任何两段文本的
        签名都退化成同一个常数向量（实测 `sum = 32×48` 恒定、两两 `max|Δ| = 0`）。

        SimHash 口径（零计数、零随机、严格集合语义）：

        * 输入 `S = set(features[scale])`（**已去重**，重复出现绝不累加）；
        * 对每条特征 `f`，`blake2b("SIM::{scale}::{f}", digest_size=8)` 的 64 个比特
          给出确定性符号向量 `s(f) ∈ {-1, +1}^dim`；
        * 集合投票 `acc[d] = Σ_{f ∈ S} s_d(f)`（纯符号和，**不是**词频）；
        * 量化为环面码 `vec[d] = +amp if acc[d] > 0 else (-amp if acc[d] < 0 else 0)`。

        饱和不再可能：桶是否占满与符号无关，`acc[d]` 的符号由特征集合本身的哈希奇偶决定，
        因此不同文本必然落到不同符号模式上（实测见 `GravitationalKeyInverter.signature_diagnostics`）。
        """
        acc = [0] * int(dim)
        for scale in scales:
            for feat in sorted(set(features.get(scale, []))):
                digest = hashlib.blake2b(
                    f"SIM::{scale}::{feat}".encode("utf-8"), digest_size=8
                ).digest()
                bits = int.from_bytes(digest, "big")
                for d in range(int(dim)):
                    acc[d] += 1 if ((bits >> d) & 1) else -1
        vec = torch.zeros(int(dim), dtype=torch.float64, device=self.device)
        for d, value in enumerate(acc):
            if value > 0:
                vec[d] = float(amplitude)
            elif value < 0:
                vec[d] = -float(amplitude)
        return vec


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
        superpose_targets: bool = True,
        key_coverage_atoms: bool = True,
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
        self.superpose_targets = bool(superpose_targets)
        self.key_coverage_atoms = bool(key_coverage_atoms)
        self.l1_group_base = float(l1_group)
        self.l1_group_calibrated = float(l1_group)
        self.atlas_ledger: Optional[AtlasBlockLedger] = None
        self.atlas: Optional[TorusWavepacketAtlas] = None
        self.atlas_diag: Dict[str, object] = {}
        self.timings: Dict[str, float] = {}

    # ------------------------------------------------------------------ 账本
    def new_ledger(
        self, *, self_contained: Optional[bool] = None, ridge: float = 1e-5
    ) -> AtlasBlockLedger:
        return AtlasBlockLedger(
            self.dim,
            num_oblique=self.num_oblique,
            eta=self.eta,
            l1_group=self.l1_group,
            ridge=float(ridge),
            device=str(self.device),
            dense_cutoff=int(self.dense_cutoff),
            num_bins=8,
            leaf_size=16,
            max_depth=3,
            self_contained=bool(self.self_contained if self_contained is None else self_contained),
        )

    # ------------------------------------------------------------ 叠加态（Z-3b）
    def superposed_keys(
        self, facts: Sequence[Tuple[str, str, str]]
    ) -> Dict[Tuple[str, str], List[str]]:
        r"""唯一 `(entity, relation)` 键 → 该键在训练集里的**全部去重合法答案集合** `Y_{e,r}`。"""
        groups: Dict[Tuple[str, str], set] = {}
        for (e, q, y) in facts:
            groups.setdefault((str(e), str(q)), set()).add(str(y))
        return {k: sorted(v) for (k, v) in groups.items()}

    def observations_superposed(
        self, facts: Sequence[Tuple[str, str, str]], entity_coords: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""**原生叠加态目标**（发现 101 的闭环修法，Z-3b）。

        按唯一 `(entity, relation)` 分组，把该键的全部去重合法答案向量叠加为**唯一**目标

            `V(u) = Σ_{y ∈ Y_{e,r}} v(r, y)`，

        于是同一 `u` 不再被要求同时等于两个不同答案码 —— 真实多值关系（81 个 `u` 带 2–4 个
        目标、132 条不可约冲突 ⇒ 理论残差下界 0.288）在**目标构造层面**被消除。
        单值关系 `|Y| = 1` 时与旧口径逐位完全一致（零回归）。
        """
        facts = self.canonicalize_facts(facts)
        groups = self.superposed_keys(facts)
        keys = sorted(groups.keys())
        us: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for (entity, query) in keys:
            if entity not in entity_coords:
                continue
            u = torus_add(
                entity_coords[entity].to(torch.int8).to(self.device),
                self.codec.query_pulse_int(query).to(self.device),
            )
            v = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
            for answer in groups[(entity, query)]:
                v = v + self.codec.answer_vector(query, answer)
            us.append(u)
            vs.append(v)
        if not us:
            return (
                torch.zeros((0, self.dim), dtype=torch.int8, device=self.device),
                torch.zeros((0, self.dim), dtype=torch.float64, device=self.device),
            )
        return torch.stack(us, dim=0), torch.stack(vs, dim=0)

    def observations(
        self, facts: Sequence[Tuple[str, str, str]], entity_coords: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """覆盖基类观测：默认走叠加态目标（`superpose_targets=False` 时回退旧口径）。"""
        if not self.superpose_targets:
            return super().observations(facts, entity_coords)
        return self.observations_superposed(facts, entity_coords)

    def calibrated_l1_group(self, num_constraints: int) -> float:
        r"""Z-3b：`l1_group` 按约束数标定 `0.05 * (54 / max(54, N))`（零新增旋钮）。

        缺口 3 已证：Group-L1 的收缩项与约束数 `N` 同阶时，`N ~ 1500` 会把 L1 强度
        相对放大 25 倍，从而误杀大量真实原子（zeta 轮 `l1_group=0` 时存活 356→920，
        `rel_err` 却几乎不变 ⇒ 证明是「过度凋亡」而非「拟合不足」）。
        """
        calibrated = float(self.l1_group_base) * (
            54.0 / max(54.0, float(max(1, int(num_constraints))))
        )
        self.l1_group_calibrated = float(calibrated)
        return float(calibrated)


    def build_key_coverage_atoms(
        self,
        facts: Sequence[Tuple[str, str, str]],
        entity_coords: Dict[str, torch.Tensor],
        layer: TorusWavepacketLayer,
    ) -> int:
        r"""Z-3b 候选覆盖：对每个训练 `(e, r)` 键补一颗**只锁该实体坐标**的原子。

        为什么必需：基类按 `(query, answer)` 分组提议候选原子，同组实体共享同一颗原子
        ⇒ 同组内不同实体在 `Φ` 上签名相同，`rank(Φ)` 远小于约束数，精确拟合原理上不可能
        （zeta 轮 `931` 原子 vs `1119` 约束、`max_component_rel_err 0.9628`）。
        本方法对每个唯一 `(e, r)` 键追加一颗「实体坐标 + 该查询总线」原子，使
        `rank(Φ) ≥ #键`，把训练残差压到几何可辨识允许的下界；跨关系泛化仍由
        `(query, answer)` 分组原子的查询总线负责（二者正交，互不干扰）。
        """
        if not self.key_coverage_atoms:
            return 0
        groups = self.superposed_keys(self.canonicalize_facts(facts))
        added = 0
        for (entity, query) in sorted(groups.keys()):
            if entity not in entity_coords:
                continue
            forbidden: set = set()
            for answer in groups[(entity, query)]:
                forbidden |= set(self.codec.behavior_support(query, answer))
            bus_centers, bus_kappas = self._query_bus_lock(query)
            before = int(layer.num_packets)
            self._append_individual_candidate(
                layer, entity, entity_coords, forbidden, bus_centers, bus_kappas
            )
            added += int(layer.num_packets) - before
        return int(added)

    def score_answer_superposed(
        self,
        delta: torch.Tensor,
        relation: str,
        candidates: Sequence[str],
        *,
        vacuum_tol: float = 1e-6,
    ) -> Dict[str, object]:
        r"""叠加态读出口径 `s_y = ⟨Δ, v(r,y)⟩ / ‖v(r,y)‖²`（Z-3b）。

        单值关系下 `‖v‖² = 4·48²` 恒为常数 ⇒ 与 L2 最近邻排名**完全一致**（零回归）；
        多值叠加态下 `Δ = Σ_y v_y`，投影系数对每个成员都是 1 ⇒ 不再因幅值折半被 L2 误杀。
        """
        vec = delta.to(torch.float64).reshape(self.dim)
        norm = float(vec.norm().item())
        if norm <= float(vacuum_tol) or not candidates:
            return {
                "decoded": "<VACUUM>", "ranking": [], "scores": {},
                "norm": norm, "is_vacuum": True,
            }
        cands = [str(c) for c in candidates]
        codes = torch.stack(
            [self.codec.answer_vector(str(relation), c) for c in cands], dim=0
        )
        denom = (codes * codes).sum(dim=1).clamp(min=1e-12)
        scores = (codes @ vec) / denom
        order = torch.argsort(scores, descending=True).tolist()
        ranking = [cands[int(i)] for i in order]
        return {
            "decoded": ranking[0],
            "ranking": ranking,
            "scores": {ranking[k]: float(scores[int(order[k])]) for k in range(len(ranking))},
            "norm": norm,
            "is_vacuum": False,
        }

    def decode_answer_superposed(
        self,
        delta: torch.Tensor,
        relation: str,
        candidates: Sequence[str],
        *,
        vacuum_tol: float = 1e-6,
    ) -> Dict[str, object]:
        """`decode_answer` 的叠加态版：返回 `decoded/ranking/scores/is_vacuum`。"""
        return self.score_answer_superposed(
            delta, relation, candidates, vacuum_tol=vacuum_tol
        )


    def compile_unified_field(
        self, facts: Sequence[Tuple[str, str, str]], entity_coords: Dict[str, torch.Tensor]
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        """M 步（图册版）：叠加态观测 + 逐键覆盖原子 → 块对角双路径求解 → 精确图册索引。"""
        facts = self.canonicalize_facts(facts)
        t0 = time.perf_counter()
        u, v = self.observations(facts, entity_coords)
        t1 = time.perf_counter()
        atoms = self.build_candidate_layer(facts, entity_coords)
        base_atoms = int(atoms.num_packets)
        key_atoms = self.build_key_coverage_atoms(facts, entity_coords, atoms)
        t2 = time.perf_counter()
        if self.atlas_ledger is None:
            self.atlas_ledger = self.new_ledger()
        self.atlas_ledger.mount("real", u, v, atoms)
        self.atlas_ledger.l1_group = self.calibrated_l1_group(int(u.shape[0]))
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
            "num_group_atoms": int(base_atoms),
            "num_key_coverage_atoms": int(key_atoms),
            # F-2.3：逐分量 `{atoms, constraints, path, rel_err}` 透传（供 `report.json` 归因残差）
            "components": list(diag.get("components") or []),
            "num_superposed_keys": int(u.shape[0]),
            "l1_group_nominal": float(self.l1_group_base),
            "l1_group_calibrated": float(self.l1_group_calibrated),
            "target_mode": "superposed" if self.superpose_targets else "per_fact",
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
        dec = self.decode_answer_superposed(out["atlas"], relation, candidates)  # type: ignore[arg-type]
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
        dec = self.decode_answer_superposed(out["atlas"], query_relation, candidates)  # type: ignore[arg-type]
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
        refit_ridge: Optional[float] = None,
        stage1_ridge: Optional[float] = None,
    ) -> Dict[str, object]:
        r"""增量挂载 / 卸载回滚 / 反序交换律（`AtlasBlockLedger(self_contained=True)`）。

        `self_contained=True` 是唯一可能实现「插入模块后未触及分量逐 bit 不变」的口径
        （发现 93）：每个分量只依赖自身约束与原子，与外部分量规模无关。

        Z-5c：`refit_ridge = 0.0` 时 `AtlasBlockLedger` 走**确定性 `gelsd` 最小范数解**
        （与缺口 3 的 S2-B 口径一致）——ridge 项一旦为正，其等价强度随全局 `N` 变化，
        反序挂载必然出现非零差；只有最小范数解才可能让交换律**逐 bit** 成立。
        `domains` 必须是**按关系分域**的真实领域模块名（同一实体的跨源关系分属不同域）。
        """
        rr = float(self.refit_ridge if refit_ridge is None else refit_ridge)
        r1 = float(1e-5 if stage1_ridge is None else stage1_ridge)
        if len(domains) < 2:
            raise ValueError("至少需要两个领域模块")
        grouped = _group_facts_by_domain(facts, domains)
        payload: Dict[str, Tuple[torch.Tensor, torch.Tensor, TorusWavepacketLayer]] = {}
        for domain in domains:
            rows = self.canonicalize_facts(grouped[domain])
            u, v = self.observations(rows, entity_coords)
            layer = self.build_candidate_layer(rows, entity_coords)
            # 版本半格审计只检验「挂载/卸载/反序」的代数性质，不检验拟合质量 ⇒
            # 这里**不加**逐键覆盖原子（否则会合成一颗巨分量，CG 解算成本爆炸而无信息增益）。
            payload[domain] = (u, v, layer)
        d0, d1 = domains[0], domains[1]

        def _forward(field: TorusWavepacketLayer, u: torch.Tensor) -> torch.Tensor:
            return field.forward(u)

        led = self.new_ledger(self_contained=self_contained, ridge=r1)
        led.mount(d0, *payload[d0])
        f0, diag0 = led.compile(debiased_refit=True, refit_ridge=rr)
        base0 = _forward(f0, payload[d0][0])
        led.mount(d1, *payload[d1])
        f01, diag01 = led.compile(debiased_refit=True, refit_ridge=rr)
        untouched_diff = float((_forward(f01, payload[d0][0]) - base0).abs().max().item())
        touched_gain = float(_forward(f01, payload[d1][0]).norm().item())
        led.unmount(d1)
        f0b, diag0b = led.compile(debiased_refit=True, refit_ridge=rr)
        rollback_diff = float((_forward(f0b, payload[d0][0]) - base0).abs().max().item())
        # 交换律必须与**同一编译历史**下的正向结果比：`led` 已经被编译过三次（缓存已被 d0 热身），
        # 而反序臂用的是全新 ledger。若直接拿 `f01` 与 `fr` 比，差异里混进了「增量缓存热身」这一
        # 非代数因素（实测四种 ridge 组合都停在 4.4e1–4.8e1，正是这个混杂项）。这里额外用
        # 全新 ledger、单次编译得到 `f_pair`，与 `fr` 同口径比较。
        pair_led = self.new_ledger(self_contained=self_contained, ridge=r1)
        pair_led.mount(d0, *payload[d0])
        pair_led.mount(d1, *payload[d1])
        f_pair, _diagp = pair_led.compile(debiased_refit=True, refit_ridge=rr)
        rev = self.new_ledger(self_contained=self_contained, ridge=r1)
        rev.mount(d1, *payload[d1])
        rev.mount(d0, *payload[d0])
        fr, _diagr = rev.compile(debiased_refit=True, refit_ridge=rr)
        swap_diff = float(
            max(
                (_forward(fr, payload[d][0]) - _forward(f_pair, payload[d][0])).abs().max().item()
                for d in (d0, d1)
            )
        )
        swap_diff_warm_cache = float(
            max(
                (_forward(fr, payload[d][0]) - _forward(f01, payload[d][0])).abs().max().item()
                for d in (d0, d1)
            )
        )
        return {
            "domains": [d0, d1],
            "self_contained": bool(self_contained),
            "refit_ridge": float(rr),
            "stage1_ridge": float(r1),
            "untouched_component_max_abs_diff": untouched_diff,
            "unmount_rollback_max_abs_diff": rollback_diff,
            "reverse_order_max_abs_diff": swap_diff,
            "reverse_order_max_abs_diff_vs_warm_cache": swap_diff_warm_cache,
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
        self.atom_tags: List[str] = []
        self.bus_orthogonality: Dict[str, object] = {"available": False}
        self.query_tags: Dict[str, str] = {"author": "author", "format": "format"}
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
    def _class_coverage(
        self, axis_sets: Sequence[set], labels: Sequence[str]
    ) -> Tuple[List[str], Dict[str, List[int]], Dict[str, Dict[int, float]]]:
        r"""每根活跃轴在每个类里的**布尔覆盖率** `p_c(a) = docs_c(a) / |docs_c|`。

        集合语义（该轴是否在该文档里出现），零词频、零顺序；只用训练集，零测试泄露。
        """
        label_list = sorted(set(str(x) for x in labels))
        idx_of: Dict[str, List[int]] = {lab: [] for lab in label_list}
        for idx, lab in enumerate(labels):
            idx_of[str(lab)].append(idx)
        axes: set = set()
        for s in axis_sets:
            axes |= s
        cov: Dict[str, Dict[int, float]] = {lab: {} for lab in label_list}
        for axis in axes:
            for lab in label_list:
                own = idx_of[lab]
                hits = sum(1 for i in own if axis in axis_sets[i])
                cov[lab][int(axis)] = float(hits) / float(max(1, len(own)))
        return label_list, idx_of, cov

    def _margin_axes(
        self,
        axis_sets: Sequence[set],
        labels: Sequence[str],
        *,
        min_docs: int = 2,
        margin: float = 0.08,
        ratio: float = 1.4,
        strict: bool = False,
        allowed: Optional[set] = None,
    ) -> Dict[str, List[int]]:
        r"""**按作品级布尔区分度选轴**（Z-2a：消灭 `meso = 0` 的结构性根因）。

        旧口径 `any(axis in other): continue`（其它类出现一次就整根否决）在真实语料上过于
        严苛：`meso` 的通用句法框几乎每类都有 ⇒ `meso` 候选原子被杀成 0。新口径是
        **布尔覆盖率的判别边距**（仍然是零频次的集合谓词）：

            `hits_c(a) >= min_docs` 且 `margin = p_c(a) − max_{c'≠c} p_{c'}(a) >= 0.08`
            且 `p_c(a) >= 1.4 · p_{¬c}(a)`；

        `strict=True`（格式模块专用）则改用精确分离谓词 `p_c(a) == 1.0 ∧ p_{¬c}(a) < 1.0`，
        保证三种外壳在各自类里**全覆盖**、在别类里**非全覆盖**（`PLAIN` 上 `shell:*` 恒零
        ⇒ 严格真空）。排序键 `(-round(margin, 4), blake2b)` 完全确定性（零随机、零顺序）。
        """
        label_list, idx_of, cov = self._class_coverage(axis_sets, labels)
        out: Dict[str, List[int]] = {}
        for lab in label_list:
            others = [l for l in label_list if l != lab]
            picked: List[Tuple[int, float]] = []
            for axis, p_c in cov[lab].items():
                if allowed is not None and int(axis) not in allowed:
                    continue
                hits = sum(1 for i in idx_of[lab] if axis in axis_sets[i])
                if hits < int(min_docs):
                    continue
                p_neg = max([cov[o].get(axis, 0.0) for o in others], default=0.0)
                if strict:
                    if not (p_c >= 1.0 - 1e-12 and p_neg < 1.0):
                        continue
                else:
                    if (p_c - p_neg) < float(margin) or p_c < float(ratio) * p_neg:
                        continue
                picked.append((int(axis), p_c - p_neg))
            picked.sort(
                key=lambda am: (-round(float(am[1]), 4), self.codec.digest(f"AX::{lab}::{am[0]}"))
            )
            out[lab] = [a for (a, _m) in picked]
        return out

    def _shell_axes(self, texts: Sequence[str]) -> set:
        r"""`macro` 区里**真实出现过的 `shell:*` 轴**（格式候选只能从这里提议）。"""
        lo, hi = SCALE_RANGES["macro"]
        out: set = set()
        for text in texts:
            for feat in self.codec.extract_multiscale_features(text)["macro"]:
                if feat.startswith("shell:"):
                    out.add(int(self.codec.axis_of(f"macro::{feat}", lo, hi)))
        return out

    @staticmethod
    def _bus_lock(
        query_pulse: Optional[torch.Tensor], kappa_query: float
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        r"""查询总线锁：`centers[bus_axis] = ±64`、`kappas[bus_axis] = κ_query`（Z-1）。

        单轴失配即 `κ_q · sin²(π·64/256) = κ_q/2`；`κ_q = 6.5` 时三根轴合计
        `q = 9.75 ≫ ln(1/η) = 2.996`，包络 `clamp(exp(-q) − η, 0) = 0` ⇒
        **不同查询的波包彼此严格真空**（不再出现 `author` / `format` 短路串线）。
        """
        bus_centers: Dict[int, float] = {}
        bus_kappas: Dict[int, float] = {}
        if query_pulse is None:
            return bus_centers, bus_kappas
        pulse = query_pulse.to(torch.float64).reshape(-1)
        for axis in torch.nonzero(pulse != 0).reshape(-1).tolist():
            bus_centers[int(axis)] = float(pulse[int(axis)].item())
            bus_kappas[int(axis)] = float(kappa_query)
        return bus_centers, bus_kappas

    def _atoms_from_axes(
        self,
        axes: Sequence[int],
        *,
        kappa: float,
        tag: str,
        query_pulse: Optional[torch.Tensor] = None,
        step: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        r"""把一组共享轴切成每颗 `3–4` 根轴的候选波包，并**显式锁上查询总线**。

        Z-1 的致命 Bug 就在这里：旧版只把查询脉冲加到输入 `u_rows` 上，而候选波包的
        `centers/kappas` 在总线维上恒为 0 ⇒ 所有波包对**任何**查询都同等激活，
        `author` 与 `format` 两个查询彻底短路（`PLAIN` 真空率 0.10、`JSON_NESTED` 场差 60.8）。
        """
        bus_centers, bus_kappas = self._bus_lock(query_pulse, self.kappa_query)
        chunks: List[Dict[str, object]] = []
        size = int(step if step is not None else self.axes_per_atom)
        for start in range(0, len(axes), max(1, size)):
            group = [int(a) for a in axes[start:start + max(1, size)]]
            if not group:
                continue
            centers = {a: self.codec.amplitude for a in group}
            kappas = {a: float(kappa) for a in group}
            centers.update(bus_centers)
            kappas.update(bus_kappas)
            chunks.append({"centers": centers, "kappas": kappas, "tag": f"{tag}|{kappa}"})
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
        query_pulse: Optional[torch.Tensor] = None,
        shell_only: bool = False,
        margin: float = 0.08,
        ratio: float = 1.4,
    ) -> List[Dict[str, object]]:
        r"""候选池（**单一池**，四类尺度公平竞争；全部锁上查询总线）。

        * `micro`：单文档活跃轴确定性取前 `axes_per_atom` 根（每类上限 `max_atoms_per_group`）；
        * `meso` / `macro` / `meso+macro`：`_margin_axes` 的判别边距共享轴，两个 κ 尺度；
        * `shell_only=True`（格式模块）：只从 `shell:*` 轴提议，且用严格分离谓词。
        """
        axis_sets = self._axis_sets(texts)
        specs: List[Dict[str, object]] = []
        budget = int(self.max_atoms_per_group)
        if shell_only:
            allowed = self._shell_axes(texts)
            merged = [set() for _ in texts]
            for i, axes in enumerate(axis_sets["macro"]):
                merged[i] |= axes
            strict = self._margin_axes(
                merged, labels, min_docs=min_docs, strict=True, allowed=allowed
            )
            # P-1（TO_ACT v2.3-zeta-fix2b）：每类改用**全部 `p_c(a) == 1.0` 的 `shell:*` 轴**的
            # 合取波包（含共有外壳轴 `brace_pair/quote_colon/outer_brace` 与本类专属轴），
            # `step = len(axes)` ⇒ **一颗原子锁全部外壳轴，绝不切片产生 1 轴尾片**。
            # 依据（发现 110）：环面码单极 `+48`，单轴原子会被普通文本的哈希碰撞填满 ⇒ `Δ=0, Q=0`
            # ⇒ 真空失效（实测 `XML_LOG` 的 `shell:cdata` 尾片点亮 60/60 条 `PLAIN`）。合取后碰撞
            # 只消掉 1 根，其余 `k-1` 根仍给 `Δ=48 ⇒ Q = 10.5·sin²(π·48/256) = 3.243 > ln 20 = 2.996`。
            label_list, _idx_of, cov = self._class_coverage(merged, labels)
            for lab in sorted(label_list):
                axes = [
                    int(axis) for (axis, p_c) in cov[lab].items()
                    if int(axis) in allowed and float(p_c) >= 1.0 - 1e-12
                ]
                if len(axes) < 2:
                    axes = sorted(set(axes) | set(strict.get(lab, [])))
                assert len(axes) >= 2, (
                    f"P-1 断言失败：格式类 {lab} 的 `p_c==1.0` 外壳轴不足 2 根"
                    "（单轴会被哈希碰撞击穿真空）"
                )
                specs.extend(self._atoms_from_axes(
                    sorted(axes), kappa=self.kappa_tight, tag=f"macro::shell::{lab}",
                    query_pulse=query_pulse, step=len(axes),
                ))
            return specs
        if "micro" in scales:
            seen: set = set()
            micro_specs: List[Dict[str, object]] = []
            for text in texts:
                pick = sorted(
                    self.codec.active_axes(text)["micro"],
                    key=lambda a: self.codec.digest(f"M::{a}"),
                )[: self.axes_per_atom]
                if len(pick) < 2 or tuple(pick) in seen:
                    continue
                seen.add(tuple(pick))
                micro_specs.extend(self._atoms_from_axes(
                    pick, kappa=self.kappa_tight, tag="micro/doc",
                    query_pulse=query_pulse, step=len(pick),
                ))
                if len(micro_specs) >= budget:
                    break
            specs.extend(micro_specs)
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
            shared = self._margin_axes(
                merged, labels, min_docs=min_docs, margin=margin, ratio=ratio
            )
            for lab in sorted(shared):
                for kappa in (self.kappa_tight, self.kappa_loose):
                    specs.extend(self._atoms_from_axes(
                        shared[lab], kappa=kappa, tag="+".join(group) + f"::{lab}",
                        query_pulse=query_pulse,
                    ))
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
        margin: float = 0.08,
        ratio: float = 1.4,
    ) -> Dict[str, object]:
        r"""编译多尺度场：**作者查询脉冲**与**格式查询脉冲**分别锁进各自的候选波包（Z-1）。

        零外验过滤不变：G6-4 仍然用完全相同的一批 `encode_multiscale_batch(texts)` 编码出的
        `z`，只换查询总线脉冲（`q="author"` / `q="format"`）；差别在于**波包自身**现在持有
        对应的总线锁，因此两条查询总线严格正交、互不串线。
        """
        texts = [str(t) for (t, _l) in docs]
        labels = [str(l) for (_t, l) in docs]
        author_pulse = self.codec.bus_pulse(query).to(torch.int32)
        specs = self._build_candidate_pool(
            texts, labels, scales=scales, min_docs=min_docs,
            query_pulse=author_pulse, margin=margin, ratio=ratio,
        )
        z = self.encode_docs(texts)
        u_rows = [torus_add(z[i].to(torch.int8), author_pulse) for i in range(len(texts))]
        v_rows = [self.codec.label_vector(lab) for lab in labels]
        if format_docs:
            f_texts = [str(r) for (r, _f) in format_docs]
            f_labels = [str(f) for (_r, f) in format_docs]
            fmt_pulse = self.codec.bus_pulse(format_query).to(torch.int32)
            specs.extend(self._build_candidate_pool(
                f_texts, f_labels, scales=("macro",), min_docs=min_docs,
                query_pulse=fmt_pulse, shell_only=True,
            ))
            fz = self.encode_docs(f_texts)
            u_rows.extend(torus_add(fz[i].to(torch.int8), fmt_pulse) for i in range(len(f_texts)))
            v_rows.extend(self.codec.label_vector(f"FMT::{lab}") for lab in f_labels)
        self.atom_scale_label = [str(s["tag"]) for s in specs]
        self.atom_tags = list(self.atom_scale_label)
        # P-2 归因需要逐原子几何（centers/kappas）与权重范数（`diag["atom_norms_exact"]`）
        self.pool_specs: List[Dict[str, object]] = list(specs)
        self.query_tags = {"author": str(query), "format": str(format_query)}
        u = torch.stack(u_rows, dim=0)
        v = torch.stack(v_rows, dim=0)
        atoms = self._layer_from_specs(specs)
        self.bus_orthogonality = self.bus_orthogonality_check(atoms, self.atom_tags)
        # Z-3b 的同一条标定律：`l1_group ← 0.05 · 54/max(54, N)`，避免 N 增大时 L1 被相对放大
        # 而误杀真实原子（zeta 轮实测：`l1=0` 时存活 356→920 而 `rel_err` 几乎不变）。
        l1_calibrated = float(self.l1_group) * (
            54.0 / max(54.0, float(max(1, int(u.shape[0]))))
        )
        ledger = AtlasBlockLedger(
            self.dim,
            num_oblique=0,
            eta=0.05,
            l1_group=l1_calibrated,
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
            "num_format_docs": int(len(format_docs)),
            "bus_lock": {
                "author_query": str(query),
                "format_query": str(format_query),
                "kappa_query": float(self.kappa_query),
            },
            "bus_orthogonality": self.bus_orthogonality_check(),
            "scale_mass": self.scale_mass(),
        })
        return stats

    def bus_orthogonality_check(
        self, layer: Optional[TorusWavepacketLayer] = None, tags: Optional[Sequence[str]] = None
    ) -> Dict[str, object]:
        r"""Z-1 硬验证：`author` 波包在 `format` 脉冲上的最大包络、反之必须**精确为 0**。

        这是「两条查询总线严格正交无串线」的唯一可证伪度量（判据不是阈值，而是 `0.0`）。
        刻意在**候选池层**（编译前）上检验：编译会把精确凋亡的原子剪掉，
        而总线锁是**提议时**写进 `centers/kappas` 的结构属性，与存活与否无关。
        """
        if layer is None:
            return dict(getattr(self, "bus_orthogonality", {"available": False}))
        tag_list = list(tags if tags is not None else getattr(self, "atom_tags", []))
        out: Dict[str, object] = {"available": False}
        m = int(layer.num_packets)
        if m == 0 or len(tag_list) != m:
            out["reason"] = f"tags({len(tag_list)}) != packets({m})"
            return out
        author_mask = torch.tensor(
            ["shell::" not in t for t in tag_list], dtype=torch.bool, device=self.device
        )
        format_mask = torch.tensor(
            ["shell::" in t for t in tag_list], dtype=torch.bool, device=self.device
        )

        def _env(pulse_name: str, mask: torch.Tensor) -> float:
            pulse = self.codec.bus_pulse(pulse_name).reshape(1, -1)
            feats = layer.features(pulse)
            real = feats[0, :m]
            imag = feats[0, m:]
            env = torch.sqrt(real * real + imag * imag)
            if int(mask.sum().item()) == 0:
                return 0.0
            return float(env[mask].max().item())

        author_on_format = _env(self.query_tags.get("format", "format"), author_mask)
        format_on_author = _env(self.query_tags.get("author", "author"), format_mask)
        out.update({
            "available": True,
            "evaluated_on": "candidate_pool_before_compile",
            "num_author_atoms": int(author_mask.sum().item()),
            "num_format_atoms": int(format_mask.sum().item()),
            "author_atoms_max_env_under_format_pulse": author_on_format,
            "format_atoms_max_env_under_author_pulse": format_on_author,
            "strictly_orthogonal": bool(author_on_format == 0.0 and format_on_author == 0.0),
        })
        return out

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
        entity_dim: int = 64,
        bus_dim: int = 16,
        style_dim: int = 64,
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
        self.style_targets_stable: Dict[str, torch.Tensor] = {}
        self.background: set = set()
        self.discriminative_feats: set = set()
        self.discriminative_stats: Dict[str, object] = {}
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

    def background_features(
        self, texts: Sequence[str], *, threshold: float = 0.85
    ) -> set:
        r"""**全语料泛用背景特征**（Z-2b 的过滤谓词，只用训练集，绝不看测试与标签）。

        在**所有作者的训练选段**里出现率 `>= threshold` 的特征（如通用逗号邻接框）对
        分类没有判别力，却会把几乎所有选段的签名推向同一区域；按 TO_ACT 规格把它们从
        签名输入集合里剔除。判据是**布尔出现率**，不是词频（出现率阈值不进入任何幅度）。
        """
        df: Dict[str, int] = {}
        for text in texts:
            feats = self.style_codec.extract_multiscale_features(str(text))
            for scale in ("meso", "macro"):
                for feat in set(feats[scale]):
                    key = f"{scale}::{feat}"
                    df[key] = df.get(key, 0) + 1
        n = float(max(1, len(texts)))
        return {k for (k, v) in df.items() if float(v) / n >= float(threshold)}

    def discriminative_feature_whitelist(
        self,
        train_texts: Dict[str, Sequence[str]],
        *,
        margin: float = 0.08,
        ratio: float = 1.4,
        min_docs: int = 2,
    ) -> Dict[str, object]:
        r"""**正向文风签名提纯**（TO_ACT F-3）：只用 `train_texts`，零测试泄露、零词频加权。

        对每条 `meso/macro` 布尔特征 $f$ 统计它在各作者训练选段上的**覆盖率**
        $p_a(f)$（`含 f 的选段数 / 该作者选段数`，纯存在性谓词），保留满足

            `max_a p_a(f) - second_max_a p_a(f) >= margin` 且 `max_a >= ratio * second_max_a`
            且跨作者出现段数 `>= min_docs`

        的白名单特征。这与 `MultiScaleFeatureCatcher._margin_axes` 完全同一套**布尔存在性**
        集合谓词（两处共享同一判据，只是作用在特征串而非维度轴上），幅度仍恒为 `±48`。
        """
        counts: Dict[str, Dict[str, int]] = {}
        totals: Dict[str, int] = {}
        for author, texts in train_texts.items():
            totals[str(author)] = max(1, len(texts))
            for text in texts:
                feats = self.style_codec.extract_multiscale_features(str(text))
                for scale in ("meso", "macro"):
                    for feat in set(feats[scale]):
                        key = f"{scale}::{feat}"
                        row = counts.setdefault(key, {})
                        row[str(author)] = int(row.get(str(author), 0)) + 1
        keep: set = set()
        margins: List[float] = []
        for key, row in counts.items():
            hits = int(sum(int(v) for v in row.values()))
            if hits < int(min_docs):
                continue
            cover = sorted(
                ((float(v) / float(totals[a]), a) for (a, v) in row.items()), reverse=True
            )
            top = float(cover[0][0])
            second = float(cover[1][0]) if len(cover) > 1 else 0.0
            gap = top - second
            if top > 0.0 and gap >= float(margin) and top >= float(ratio) * max(second, 1e-9):
                keep.add(key)
                margins.append(gap)
        per_author: Dict[str, int] = {}
        for key in keep:
            row = counts[key]
            best = max(sorted(row), key=lambda a: (row[a], a))
            per_author[best] = per_author.get(best, 0) + 1
        self.discriminative_feats = keep
        self.discriminative_stats = {
            "num_candidate_feats": int(len(counts)),
            "num_discriminative_feats": int(len(keep)),
            "per_author": dict(sorted(per_author.items())),
            "mean_margin": (sum(margins) / len(margins)) if margins else 0.0,
            "min_margin": min(margins) if margins else 0.0,
            "margin_threshold": float(margin),
            "ratio_threshold": float(ratio),
        }
        return dict(self.discriminative_stats)

    def _filtered(
        self,
        features: Dict[str, List[str]],
        background: Optional[set] = None,
        keep: Optional[set] = None,
    ) -> Dict[str, List[str]]:
        bg = self.background if background is None else background
        allow = self.discriminative_feats if keep is None else keep
        return {
            scale: [
                f for f in features.get(scale, [])
                if f"{scale}::{f}" not in bg and (not allow or f"{scale}::{f}" in allow)
            ]
            for scale in ("meso", "macro")
        }

    def style_target(
        self, texts: Sequence[str], *, min_docs: int = 2, background: Optional[set] = None
    ) -> torch.Tensor:
        r"""`v_style(a) ∈ {-48, 0, +48}^{style_dim}`：稳定特征集合的 SimHash 符号签名。"""
        feats = self.stable_features(texts, min_docs=min_docs)
        vec = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        vec[: self.style_dim] = self.style_codec.simhash_signature(
            self._filtered(feats, background), dim=self.style_dim
        )
        return vec

    def observe(self, text: str, *, background: Optional[set] = None) -> torch.Tensor:
        r"""测试选段的观测文风签名 `v_obs(T)`（同一编码器、同一哈希、绝不看作者名）。"""
        feats = self.style_codec.extract_multiscale_features(str(text))
        vec = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        vec[: self.style_dim] = self.style_codec.simhash_signature(
            self._filtered(feats, background), dim=self.style_dim
        )
        return vec

    def style_target_majority(
        self, texts: Sequence[str], *, background: Optional[set] = None
    ) -> torch.Tensor:
        r"""**位置多数票 SimHash 目标** `v_style(a) ∈ {-48, 0, +48}^{64}`（Z-2b 的可比性修正）。

        为什么必须修正（本轮实测的严格证明）：按 TO_ACT 原文用「跨 ≥2 篇作品的**稳定特征集合**」
        做 SimHash 时，稳定集合有 ~10³ 条特征、而一段测试文本只有 ~25 条 ⇒ 两者签名几乎正交
        （实测 `cos(v_obs, v_style_true) = 0.135`）。于是**真作者阱的能量比原点还高**：
        `E(真阱) = ‖v_obs − v_style_true‖² ≈ 505² = 255025 > E(0) = ‖v_obs‖² = 147456`，
        退火当然拒绝移动（实测 `energy_ratio 0.958`、`displacement 46.7`）——这不是优化失败，
        而是**目标与观测不同分布**导致的反演不可定义。

        修正口径（仍然零词频加权、零随机、幅度恒 `±48`）：把每位作者训练集里的**每一段**
        各自映射成签名 `s_i ∈ {±48}^64`，再逐维取**符号多数**：

            `acc[d] = Σ_i s_i[d]`，`v_style(a)[d] = +48 if acc[d] > 0 else (-48 if < 0 else 0)`。

        这样目标与观测**同分布、同量级、同语义**（都是「一段中文的 meso+macro 句法指纹」），
        且幅度仍是常数 ⇒ 不引入任何词频/计数打分，只把「段级存在性」聚合成一个质心符号。
        """
        acc = torch.zeros(self.style_dim, dtype=torch.float64)
        for text in texts:
            feats = self.style_codec.extract_multiscale_features(str(text))
            acc = acc + self.style_codec.simhash_signature(
                self._filtered(feats, background), dim=self.style_dim
            )
        head = torch.zeros(self.style_dim, dtype=torch.float64, device=self.device)
        head[acc > 0] = 48.0
        head[acc < 0] = -48.0
        vec = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        vec[: self.style_dim] = head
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
        all_texts = [str(t) for a in self.authors for t in train_texts[a]]
        self.background = self.background_features(all_texts)
        # F-3：先用**纯训练集布尔覆盖率**提纯出区分性特征白名单，再编目标/观测签名
        self.discriminative_stats = self.discriminative_feature_whitelist(train_texts)
        specs: List[Dict[str, object]] = []
        for index, author in enumerate(self.authors):
            z = self.author_coord(index)
            self.author_coords[author] = z
            # TO_ACT 原文口径（稳定特征集合 SimHash）保留作**诊断对照**；
            # 实际编译用「位置多数票」口径（同分布可比，见 `style_target_majority`）。
            self.style_targets_stable[author] = self.style_target(
                train_texts[author], min_docs=min_docs
            )
            self.style_targets[author] = self.style_target_majority(train_texts[author])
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
            "background_features_filtered": int(len(self.background)),
            "num_discriminative_feats": int(len(self.discriminative_feats)),
            "discriminative": dict(self.discriminative_stats),
            "signature_diagnostics": self.signature_diagnostics(),
            "input_breakdown": self.input_breakdown(),
        }

    def signature_diagnostics(self) -> Dict[str, object]:
        r"""Z-2b 硬诊断：证明签名**不再**是常数坍塌（发现 102 的闭环校验）。

        输出（全部为真实几何量，零阈值）：
        * 每位作者签名的非零维数 / 正负分维数 / `sum`（旧口径恒为 `32×48`）；
        * 任意两位作者 `v_style` 之间的 L2 距离、余弦相似度、逐位不同的维数。
        """
        profiles: Dict[str, Dict[str, object]] = {}
        for author in self.authors:
            vec = self.style_targets[author][: self.style_dim]
            pos = int((vec > 0).sum().item())
            neg = int((vec < 0).sum().item())
            profiles[author] = {
                "sum": float(vec.sum().item()),
                "num_positive_dims": pos,
                "num_negative_dims": neg,
                "num_nonzero_dims": pos + neg,
                "num_zero_dims": int(self.style_dim) - pos - neg,
            }

        def _pairs(targets: Dict[str, torch.Tensor]) -> List[Dict[str, object]]:
            out: List[Dict[str, object]] = []
            if not targets:
                return out
            names = [a for a in self.authors if a in targets]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a = targets[names[i]][: self.style_dim]
                    b = targets[names[j]][: self.style_dim]
                    denom = float(a.norm().item()) * float(b.norm().item())
                    out.append({
                        "pair": [names[i], names[j]],
                        "l2": float((a - b).norm().item()),
                        "cosine": float((a @ b).item()) / max(1e-12, denom),
                        "num_dims_differing": int((a != b).sum().item()),
                        "max_abs_diff": float((a - b).abs().max().item()),
                    })
            return out

        pairs = _pairs(self.style_targets)
        pairs_stable = _pairs(self.style_targets_stable)
        return {
            "style_dim": int(self.style_dim),
            "target_construction": "position_majority_of_per_segment_simhash",
            "profiles": profiles,
            "pairs": pairs,
            "pairs_spec_literal_stable_set": pairs_stable,
            "collapse_free": bool(
                len(pairs) == 0 or all(float(p["max_abs_diff"]) > 0.0 for p in pairs)
            ),
        }

    def observation_margins(
        self, texts: Sequence[str], gold: Sequence[str]
    ) -> Dict[str, object]:
        r"""测试观测签名 `v_obs(T)` 到**真作者** vs **错误作者** `v_style` 的平均距离。"""
        dist_true: List[float] = []
        dist_wrong: List[float] = []
        rows: List[Dict[str, object]] = []
        for text, author in zip(texts, gold):
            obs = self.observe(str(text))[: self.style_dim]
            per = {
                a: float((obs - self.style_targets[a][: self.style_dim]).norm().item())
                for a in self.authors
            }
            if str(author) not in per:
                continue
            dist_true.append(per[str(author)])
            wrong = [d for (a, d) in per.items() if a != str(author)]
            if wrong:
                dist_wrong.append(float(sum(wrong)) / float(len(wrong)))
            if len(rows) < 5:
                nearest = min(sorted(per), key=lambda a: per[a])
                rows.append({
                    "gold": str(author),
                    "dist_to_true": per[str(author)],
                    "nearest_author": nearest,
                    "nearest_is_true": bool(nearest == str(author)),
                })
        mean_true = sum(dist_true) / max(1, len(dist_true))
        mean_wrong = sum(dist_wrong) / max(1, len(dist_wrong))
        return {
            "mean_distance_to_true_author": mean_true,
            "mean_distance_to_wrong_authors": mean_wrong,
            "margin_wrong_minus_true": mean_wrong - mean_true,
            "num_observations": len(dist_true),
            "samples": rows,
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
    def _invert_from(
        self, obs: torch.Tensor, z0: torch.Tensor, *, anneal: bool
    ) -> Dict[str, object]:
        r"""单起点：冻结正向场退火下降 `min_z ||Phi_fwd(z+q_style) - v_obs||^2`。"""
        layer = self.field
        if layer is None:
            raise RuntimeError("正向场尚未编译")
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
            "z_init": [int(x) for x in z0.reshape(-1).tolist()],
        }

    def invert(
        self,
        obs: torch.Tensor,
        *,
        anneal: bool = True,
        z_init: Optional[torch.Tensor] = None,
        multi_start: bool = True,
        start_values: Sequence[float] = (-96.0, -32.0, 32.0, 96.0),
    ) -> Dict[str, object]:
        r"""**确定性对称多起点**反演（TO_ACT F-3）：纯按冻结场最终势能取全局最低解。

        起点只有「中立原点 `0`」加上沿 `dim0` 均匀铺开的 4 个固定点
        `[-96, -32, +32, +96]`（`coord_spacing=64` 的半格），**完全不看任何作者坐标位置**，
        零随机源；单起点口径由 `multi_start=False` 复现，供 A/B 对照。
        """
        if z_init is not None:
            starts = [z_init.to(torch.float64).to(self.device).reshape(self.dim)]
        else:
            starts = [torch.zeros(self.dim, dtype=torch.float64, device=self.device)]
            if multi_start:
                for value in start_values:
                    start = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
                    start[0] = float(value)
                    starts.append(start)
        single = self._invert_from(obs, starts[0], anneal=anneal)
        runs = [single] if len(starts) == 1 else [
            self._invert_from(obs, start, anneal=anneal) for start in starts
        ]
        best = min(range(len(runs)), key=lambda i: (float(runs[i]["energy_final"]), i))
        out = dict(runs[best])
        out["multi_start"] = {
            "num_starts": int(len(runs)),
            "energies_final": [float(r["energy_final"]) for r in runs],
            "decoded_per_start": [str(r["decoded"]) for r in runs],
            "start_dim0": [float(start[0].item()) for start in starts],
            "best_index": int(best),
            "single_start_decoded": str(single["decoded"]),
            "single_start_energy_final": float(single["energy_final"]),
        }
        return out












