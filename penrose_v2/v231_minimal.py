r"""Penrose v2.3.1 —— 奥卡姆剃刀极简核心（自学习连续 $\kappa$ + 字符有向图原生开口说话）。

本模块**只**定义 4 个类，全部建立在已封档的精确基础设施之上
（`TorusWavepacketLayer` / `canonicalize_unique_samples` / `TorusWavepacketAtlas` /
`AtlasBlockLedger` / `build_layer_from_rows` / `torus_add` / `torus_diff`）。

硬约束（`TO_ACT.md` §0 红线，由 `audit_integrity_gate.py` 静态扫描）：
* 零 `json` / `xml` / `re` / `random` 导入；唯一随机源是 `blake2b`；
* 零人工维度分仓（不得出现 v2.3 的 4 个静态子空间名），$D$ 维完全同构；
* 零局部字符划窗（不得出现 v2.3 的滑窗特征名），隐状态是**严格一步马尔可夫递推**；
* 零激活函数（只用 `clamp(min=0)`、幂、`exp`、`sin/cos/atan2` 等圆环几何运算）；
* 零频次/计数加权（`canonicalize_unique_samples` 去重 + 集合并 `∪` 半格）。

四类：
1. `ContinuousTorusState` —— 统一单态一步递推器（连续物理色散谱，无分仓无划窗）；
2. `DirectedSurfaceGraph` —— 字符前后缀有向图 $G=(V,E)$（纯布尔集合半格）；
3. `AdaptiveKappaWavepacketBuilder` —— 模型自学习各向异性连续 $\kappa_{m,d}\ge 0$；
4. `MinimalPenroseCore` —— 统一极简整机门面（挂载/编译/开口说话/Dropout 补全/能量）。
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2.torus_math import torus_add, torus_diff
from penrose_v2.v23_atlas_ops import (
    AtlasBlockLedger,
    TorusWavepacketAtlas,
    build_layer_from_rows,
)
from penrose_v2.v23_field_ops import smooth_torus_diff
from penrose_v2.wavepacket_layer import (
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)

MOD = 256.0
TWO_PI = 2.0 * math.pi
MOD_OVER_TWO_PI = MOD / TWO_PI
TWO_PI_OVER_MOD = TWO_PI / MOD
PI_OVER_MOD = math.pi / MOD
BOS = "\u0002"
EOS = "\u0003"
_U32 = 4294967296.0


class ContinuousTorusState:
    r"""统一单态一步递推器：**无划窗、无分仓**的连续物理色散谱。

    对 $d=0..D-1$，令 $s_d=d/\max(1,D-1)$：
    $$\gamma_d = 1-(1-\gamma_{\min})\left(\frac{1-\gamma_{\max}}{1-\gamma_{\min}}\right)^{s_d},
      \qquad \omega_d = \omega_{\text{base}}(1-\gamma_d)$$

    快衰减维（$\gamma_d\approx0.2$）旋转快 ⇒ 天然对紧邻字符顺序极度敏感；
    慢衰减维（$\gamma_d\approx0.995$）旋转近零 ⇒ 天然位置平移不变、自动累积长程文风。
    **没有任何人为区间划分**：谁快谁慢完全由物理谱决定，事后观测（四分位）不参与建模。
    """

    def __init__(
        self,
        dim: int = 256,
        gamma_min: float = 0.20,
        gamma_max: float = 0.995,
        omega_base: float = 1.618033988749895,
        target_norm: float = 48.0,
        device: str = "cpu",
        cache_limit: int = 200000,
    ) -> None:
        self.dim = int(dim)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.omega_base = float(omega_base)
        self.target_norm = float(target_norm)
        self.device = torch.device(device)
        self.cache_limit = int(cache_limit)
        s = torch.arange(self.dim, dtype=torch.float64) / float(max(1, self.dim - 1))
        ratio = (1.0 - self.gamma_max) / (1.0 - self.gamma_min)
        self.gamma = (1.0 - (1.0 - self.gamma_min) * torch.pow(ratio, s)).to(self.device)
        self.omega = (self.omega_base * (1.0 - self.gamma)).to(self.device)
        self.alpha = self.target_norm / math.sqrt(float(self.dim))
        self._phase_cache: Dict[str, torch.Tensor] = {}
        self._code_cache: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ 确定性映射
    def _digest_bytes(self, tag: str, need: int) -> torch.Tensor:
        """`blake2b` 分块扩展 → uint8 缓冲（唯一随机源，零 `random`）。"""
        seed = tag.encode("utf-8")
        buf = bytearray()
        counter = 0
        while len(buf) < need:
            buf.extend(
                hashlib.blake2b(seed + counter.to_bytes(4, "little"), digest_size=64).digest()
            )
            counter += 1
        return torch.frombuffer(buf, dtype=torch.uint8)[:need]

    def _phase_from_tag(self, tag: str) -> torch.Tensor:
        """标签 → $[0,2\pi)^D$ 相位向量（确定性、与调用顺序无关、带缓存）。"""
        cached = self._phase_cache.get(tag)
        if cached is not None:
            return cached
        raw = self._digest_bytes(tag, 4 * self.dim).to(torch.int64).reshape(self.dim, 4)
        num = (raw[:, 0] << 24) | (raw[:, 1] << 16) | (raw[:, 2] << 8) | raw[:, 3]
        phase = num.to(torch.float64) / _U32 * TWO_PI
        if len(self._phase_cache) >= self.cache_limit:
            self._phase_cache.clear()
        self._phase_cache[tag] = phase
        return phase

    def edge_phase(self, prev_ch: str, curr_ch: str) -> torch.Tensor:
        """一步转移边 $(x_{t-1}\to x_t)$ 的相位，与有向图 $G$ 的边对象严格同源。"""
        return self._phase_from_tag("v231_edge:%s\x1f%s" % (prev_ch, curr_ch))

    def target_code(self, symbol: str) -> torch.Tensor:
        """标签 → 等模长稠密 Rademacher 码 $\in\{-\alpha,+\alpha\}^D$（$\|y\|_2=$ `target_norm`）。"""
        cached = self._code_cache.get(symbol)
        if cached is not None:
            return cached
        raw = self._digest_bytes("v231_sym:%s" % symbol, self.dim).to(torch.int64)
        sign = (raw & 1).to(torch.float64) * 2.0 - 1.0
        code = sign * self.alpha
        if len(self._code_cache) >= self.cache_limit:
            self._code_cache.clear()
        self._code_cache[symbol] = code
        return code

    # ------------------------------------------------------------------ 一步递推
    def init_state(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """全零复相量初态（float64）。"""
        return (
            torch.zeros(self.dim, dtype=torch.float64, device=self.device),
            torch.zeros(self.dim, dtype=torch.float64, device=self.device),
        )

    def step(
        self,
        u_re: torch.Tensor,
        u_im: torch.Tensor,
        prev_ch: str,
        curr_ch: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""$u_{t+1,d}=\gamma_d e^{i\omega_d}u_{t,d}+(1-\gamma_d)e^{i\phi_d}$，$h_{t+1}=\frac{256}{2\pi}\arg u_{t+1}$。"""
        phi = self.edge_phase(prev_ch, curr_ch)
        g, w = self.gamma, self.omega
        cw = torch.cos(w)
        sw = torch.sin(w)
        new_re = g * (cw * u_re - sw * u_im) + (1.0 - g) * torch.cos(phi)
        new_im = g * (sw * u_re + cw * u_im) + (1.0 - g) * torch.sin(phi)
        mag = torch.sqrt(new_re * new_re + new_im * new_im)
        h = (torch.atan2(new_im, new_re) % TWO_PI) * MOD_OVER_TWO_PI
        h = torch.where(mag < 1e-12, torch.zeros_like(h), h)
        return new_re, new_im, h

    def encode_sequence(
        self, text: str, bos: str = BOS
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """沿 `bos + text` 单步演进：返回逐字符隐状态 [T, D] 与末态复相量。"""
        u_re, u_im = self.init_state()
        rows: List[torch.Tensor] = []
        prev = bos
        for ch in text:
            u_re, u_im, h = self.step(u_re, u_im, prev, ch)
            rows.append(h)
            prev = ch
        if not rows:
            return (
                torch.zeros((0, self.dim), dtype=torch.float64, device=self.device),
                (u_re, u_im),
            )
        return torch.stack(rows, dim=0), (u_re, u_im)

    def encode_final(self, text: str, bos: str = BOS) -> torch.Tensor:
        """整段文本末态 $h_T\in[0,256)^D$（文风 / 外壳不变性测试的唯一输入）。"""
        _rows, (u_re, u_im) = self.encode_sequence(text, bos=bos)
        mag = torch.sqrt(u_re * u_re + u_im * u_im)
        h = (torch.atan2(u_im, u_re) % TWO_PI) * MOD_OVER_TWO_PI
        return torch.where(mag < 1e-12, torch.zeros_like(h), h)

    def relation_delta(self, relation_tag: str) -> torch.Tensor:
        """关系标签 → 全 $D$ 维统一环面位移 $\delta(r)$（**零 `bus` 分仓**）。"""
        phase = self._phase_from_tag("v231_rel:%s" % relation_tag)
        return torch.round(phase * MOD_OVER_TWO_PI) % MOD

    def encode_entity_query(self, entity_z: torch.Tensor, relation_tag: str) -> torch.Tensor:
        """结构化事实 $(e,r,o)$ 的查询态：环面群加法 $h=(z(e)+\delta(r))\bmod 256$。"""
        delta = self.relation_delta(relation_tag).to(torch.int32)
        return torus_add(entity_z.to(torch.int8).reshape(-1), delta).to(torch.float64)


class DirectedSurfaceGraph:
    r"""字符前后缀有向图 $G=(V,E)$：$E=\{(a,b)\}$ 纯布尔集合，**零频次**。

    半格三律由集合语义天然保证：并 $E_1\cup E_2$ 可交换、幂等、且卸载可按层精确回滚
    （父对象永远持有全部活跃层的图，`fingerprint()` 用于审计「回滚后图逐 bit 复原」）。
    """

    BOS = BOS
    EOS = EOS

    def __init__(self) -> None:
        self.edges: set = set()
        self.succ_map: Dict[str, set] = {}
        self.pred_map: Dict[str, set] = {}

    # ------------------------------------------------------------------ 观测
    def observe_sequence(self, text: str) -> None:
        """并入 `(BOS, text[0])`、全部一步转移、`(text[-1], EOS)`。"""
        if not text:
            return
        prev = self.BOS
        for ch in text:
            self._add_edge(prev, ch)
            prev = ch
        self._add_edge(prev, self.EOS)

    def _add_edge(self, a: str, b: str) -> None:
        if (a, b) in self.edges:
            return
        self.edges.add((a, b))
        self.succ_map.setdefault(a, set()).add(b)
        self.pred_map.setdefault(b, set()).add(a)

    def observe_many(self, texts: Sequence[str]) -> None:
        for text in texts:
            self.observe_sequence(text)

    # ------------------------------------------------------------------ 半格
    def copy(self) -> "DirectedSurfaceGraph":
        out = DirectedSurfaceGraph()
        out.edges = set(self.edges)
        for a, bs in self.succ_map.items():
            out.succ_map[a] = set(bs)
        for b, as_ in self.pred_map.items():
            out.pred_map[b] = set(as_)
        return out

    def union(self, other: "DirectedSurfaceGraph") -> "DirectedSurfaceGraph":
        out = self.copy()
        for (a, b) in other.edges:
            out._add_edge(a, b)
        return out

    # ------------------------------------------------------------------ 查询
    def successors(self, prev_ch: str) -> List[str]:
        return sorted(self.succ_map.get(prev_ch, ()))

    def predecessors(self, next_ch: str) -> List[str]:
        return sorted(self.pred_map.get(next_ch, ()))

    def between(self, prev_ch: str, next_ch: str) -> Tuple[List[str], bool]:
        """$\mathcal{C}=\mathrm{succ}(a)\cap\mathrm{pred}(b)$；空则退回并集并标 `used_fallback`。"""
        inter = self.succ_map.get(prev_ch, set()) & self.pred_map.get(next_ch, set())
        if inter:
            return sorted(inter), False
        fallback = self.succ_map.get(prev_ch, set()) | self.pred_map.get(next_ch, set())
        return sorted(fallback), True

    def fingerprint(self) -> str:
        """对 `sorted(edges)` 做 `blake2b` 指纹（半格一致性审计用）。"""
        h = hashlib.blake2b(digest_size=16)
        for (a, b) in sorted(self.edges):
            h.update(a.encode("utf-8"))
            h.update(b"\x1f")
            h.update(b.encode("utf-8"))
            h.update(b"\x1e")
        return h.hexdigest()


def _torus_signed(x: torch.Tensor) -> torch.Tensor:
    """有符号最短环面差 $((x+128)\bmod 256)-128\ \in[-128,128)$。"""
    return torch.remainder(x + 128.0, MOD) - 128.0


def _circular_mean(rows: torch.Tensor) -> torch.Tensor:
    r"""去重圆均值 $c_d=\frac{256}{2\pi}\operatorname{atan2}(\sum\sin\theta,\sum\cos\theta)$。"""
    ang = TWO_PI_OVER_MOD * rows
    s = torch.sin(ang).sum(dim=0)
    c = torch.cos(ang).sum(dim=0)
    return torch.remainder(torch.atan2(s, c) * MOD_OVER_TWO_PI, MOD)


class AdaptiveKappaWavepacketBuilder:
    r"""模型自学习各向异性连续 $\kappa_{m,d}\in[0,\kappa_{\max}]$（零人工 $\kappa$、零分仓）。

    每颗波包从「去重正支持集 $\mathcal{P}_m$」与「Top-$K$ 近邻硬负集 $\mathcal{N}_m$」的环面几何中
    自行长出各向异性 $\kappa$。目标泛函（纯二次包络保真 + 真空隔离 + $L_1$ 稀疏，**零激活函数**）：

    $$\mathcal{J}(\kappa)=\frac{1}{|\mathcal{P}|}\sum_{\mathcal{P}}(E_\kappa-1)^2
      +\frac{w_{\text{neg}}}{|\mathcal{N}|}\sum_{\mathcal{N}}E_\kappa^2+\lambda_\kappa\sum_d\kappa_d,
      \qquad E_\kappa(h)=\exp\!\big(-\textstyle\sum_d\kappa_d\sin^2\frac{\pi(h_d-c_d)}{256}\big)$$

    解析梯度直接走确定性近端梯度下降（`clamp` 到 $[0,\kappa_{\max}]$，$<10^{-3}$ 精确归零），
    零 `autograd`、零随机数、零频次权重：`canonicalize_unique_samples` 保证样本与排列/重复次数无关。
    """

    def __init__(
        self,
        dim: int,
        eta: float = 0.05,
        kappa_max: float = 24.0,
        l1_kappa: float = 0.015,
        max_hard_neg: int = 64,
        pgd_steps: int = 60,
        pgd_lr: float = 2.5,
        max_split_depth: int = 6,
        min_pos_envelope: float = 0.55,
        max_neg_bleed: float = 0.12,
        w_neg: float = 2.0,
        device: str = "cpu",
    ) -> None:
        self.dim = int(dim)
        self.eta = float(eta)
        self.kappa_max = float(kappa_max)
        self.l1_kappa = float(l1_kappa)
        self.max_hard_neg = int(max_hard_neg)
        self.pgd_steps = int(pgd_steps)
        self.pgd_lr = float(pgd_lr)
        self.max_split_depth = int(max_split_depth)
        self.min_pos_envelope = float(min_pos_envelope)
        self.max_neg_bleed = float(max_neg_bleed)
        self.w_neg = float(w_neg)
        self.device = torch.device(device)

    # ------------------------------------------------------------------ 工具
    @staticmethod
    def target_key(y: torch.Tensor) -> bytes:
        """目标向量的确定性内容哈希（同一目标 ⇒ 同一桶，**零频次**）。"""
        return hashlib.blake2b(
            y.detach().to("cpu").contiguous().numpy().tobytes(), digest_size=16
        ).digest()

    @staticmethod
    def _sq(rows: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        """$S_{i,d}=\sin^2(\pi(h_{i,d}-c_d)/256)$。"""
        return torch.sin(PI_OVER_MOD * (rows - center.unsqueeze(0))).pow(2)

    def _envelope(self, kappa: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return torch.exp(-(kappa.unsqueeze(0) * s).sum(dim=-1))

    def _optimize(
        self, pos: torch.Tensor, neg: torch.Tensor, center: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """单簇解析梯度 PGD：返回 `(kappa, envelope_curve)` 诊断。"""
        s_pos = self._sq(pos, center)
        has_neg = int(neg.shape[0]) > 0
        s_neg = self._sq(neg, center) if has_neg else torch.zeros((0, self.dim),
                                                                 dtype=torch.float64)
        mean_pos = s_pos.mean(dim=0)
        mean_neg = s_neg.mean(dim=0) if has_neg else torch.zeros(self.dim, dtype=torch.float64)
        kappa = torch.clamp((mean_neg - mean_pos) / (mean_pos + 0.05), min=0.0, max=4.0)
        for _ in range(self.pgd_steps):
            e_pos = self._envelope(kappa, s_pos)
            g = -2.0 * (((e_pos - 1.0) * e_pos).unsqueeze(1) * s_pos).mean(dim=0)
            if has_neg:
                e_neg = self._envelope(kappa, s_neg)
                g = g + 2.0 * self.w_neg * ((e_neg * e_neg).unsqueeze(1) * s_neg).mean(dim=0)
            kappa = torch.clamp(kappa - self.pgd_lr * (g + self.l1_kappa),
                                min=0.0, max=self.kappa_max)
            kappa = torch.where(kappa < 1e-3, torch.zeros_like(kappa), kappa)
        return kappa, torch.zeros((0,), dtype=torch.float64)

    def _split(self, pos: torch.Tensor, center: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """确定性二分：取圆方差最大维 $d^*$ 的符号划分（全同侧则按中位数 / 最远两锚点）。"""
        ang = TWO_PI_OVER_MOD * pos
        resultant = torch.sqrt(torch.sin(ang).sum(dim=0).pow(2) + torch.cos(ang).sum(dim=0).pow(2))
        circ_var = 1.0 - resultant / float(pos.shape[0])
        d_star = int(torch.argmax(circ_var).item())
        delta = _torus_signed(pos[:, d_star] - center[d_star])
        left = delta < 0.0
        if bool(left.any()) and bool((~left).any()):
            return pos[left], pos[~left]
        order = torch.argsort(delta, stable=True)
        mid = int(pos.shape[0]) // 2
        return pos[order[:mid]], pos[order[mid:]]

    def _hard_neg(self, center: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
        """确定性硬负筛选：按环面平均 $\sin^2$ 距离升序取前 `max_hard_neg`（零随机）。"""
        if others.numel() == 0:
            return others.reshape(0, self.dim)
        dist = self._sq(others, center).mean(dim=-1)
        order = torch.argsort(dist, stable=True)
        return others[order[: self.max_hard_neg]]

    def build(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        r"""去重 → 按目标桶 → 逐簇自学习 $\kappa$ + 多模态分裂；返回 `(centers, kappa, stats)`。"""
        u_i8, v_u = canonicalize_unique_samples(
            torch.remainder(inputs.round(), MOD).to(torch.int8).to(self.device),
            targets.to(torch.float64).to(self.device),
        )
        u = u_i8.to(torch.float64)
        n = int(u.shape[0])
        stats: Dict[str, object] = {
            "num_raw_samples": int(inputs.shape[0]),
            "num_unique_samples": n,
            "num_targets": 0,
            "num_packets": 0,
            "split_events": 0,
            "unsatisfied_clusters": 0,
            "eta": self.eta,
        }
        if n == 0:
            zero = torch.zeros((0, self.dim), dtype=torch.float64)
            return zero, zero.clone(), stats
        buckets: Dict[bytes, List[int]] = {}
        for i in range(n):
            buckets.setdefault(self.target_key(v_u[i]), []).append(i)
        keys = sorted(buckets.keys())
        stats["num_targets"] = len(keys)
        centers: List[torch.Tensor] = []
        kappas: List[torch.Tensor] = []
        split_events = [0]
        unsatisfied = [0]

        def _recurse(pos: torch.Tensor, other: torch.Tensor, depth: int) -> None:
            center = _circular_mean(pos)
            neg = self._hard_neg(center, other)
            kappa, _ = self._optimize(pos, neg, center)
            e_pos = self._envelope(kappa, self._sq(pos, center))
            cover_ok = bool((e_pos >= self.min_pos_envelope).all().item())
            bleed = (
                float(self._envelope(kappa, self._sq(neg, center)).max().item())
                if int(neg.shape[0]) > 0
                else 0.0
            )
            if cover_ok and bleed <= self.max_neg_bleed:
                centers.append(center)
                kappas.append(kappa)
                return
            if depth >= self.max_split_depth or int(pos.shape[0]) < 2:
                centers.append(center)
                kappas.append(kappa)
                unsatisfied[0] += 1
                return
            left, right = self._split(pos, center)
            split_events[0] += 1
            _recurse(left, other, depth + 1)
            _recurse(right, other, depth + 1)

        for key in keys:
            idx = buckets[key]
            mask = torch.ones(n, dtype=torch.bool, device=u.device)
            mask[torch.tensor(idx, dtype=torch.long, device=u.device)] = False
            _recurse(u[idx], u[mask], 0)
        centers_t = torch.stack(centers, dim=0)
        kappa_t = torch.stack(kappas, dim=0)
        active = kappa_t > 0.0
        stats.update(
            {
                "num_packets": int(centers_t.shape[0]),
                "split_events": int(split_events[0]),
                "unsatisfied_clusters": int(unsatisfied[0]),
                "mean_active_axes": float(active.to(torch.float64).sum(dim=1).mean().item()),
                "active_axis_ratio": float(active.to(torch.float64).mean().item()),
                "kappa_mass_by_dim": [float(x) for x in kappa_t.sum(dim=0).tolist()],
            }
        )
        return centers_t, kappa_t, stats


class MinimalPenroseCore:
    r"""统一极简整机门面：状态编码器 + 有向图 + 自学习 $\kappa$ + 精确稀疏编译 + 开口说话。

    版本语义由 `AtlasBlockLedger` 承担（挂载/卸载 + Group-$L_1$ 精确 $0.0$ 凋亡 + Post-LASSO 无偏重解），
    每个挂载层自带一张 `DirectedSurfaceGraph`，总图永远是全部活跃层图的**精确集合并** $\bigcup_k G_k$，
    因此卸载回滚时场与图都能逐 bit 复原。
    """

    def __init__(
        self,
        dim: int = 256,
        eta: float = 0.05,
        l1_group: float = 0.02,
        ridge: float = 1e-5,
        device: str = "cpu",
        state_kwargs: Optional[Dict[str, object]] = None,
        builder_kwargs: Optional[Dict[str, object]] = None,
    ) -> None:
        self.dim = int(dim)
        self.eta = float(eta)
        self.device = torch.device(device)
        self.state_encoder = ContinuousTorusState(
            dim=self.dim, device=device, **(state_kwargs or {})
        )
        self.builder = AdaptiveKappaWavepacketBuilder(
            dim=self.dim, eta=self.eta, device=device, **(builder_kwargs or {})
        )
        self.ledger = AtlasBlockLedger(
            dim=self.dim, num_oblique=0, eta=self.eta,
            l1_group=float(l1_group), ridge=float(ridge), device=device,
        )
        self.layer_graphs: Dict[str, DirectedSurfaceGraph] = {}
        self.pool: Optional[TorusWavepacketLayer] = None
        self.atlas: Optional[TorusWavepacketAtlas] = None
        self.diag: Dict[str, object] = {}
        self.layer_stats: Dict[str, Dict[str, object]] = {}

    # ------------------------------------------------------------------ 图
    @property
    def surface_graph(self) -> DirectedSurfaceGraph:
        """当前全部活跃层有向图的精确集合并（`∪` 半格，零频次）。"""
        out = DirectedSurfaceGraph()
        for name in sorted(self.layer_graphs.keys()):
            for (a, b) in sorted(self.layer_graphs[name].edges):
                out._add_edge(a, b)
        return out

    # ------------------------------------------------------------------ 挂载
    def mount_samples(
        self,
        layer_name: str,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        graph: Optional[DirectedSurfaceGraph] = None,
        auto_adapt_kappa: bool = True,
        custom_packets: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, object]:
        """去重后自学习 $\kappa$（或接受外部波包）→ 装配精确层 → 挂载版本层。"""
        if custom_packets is not None:
            centers, kappa = custom_packets
            stats: Dict[str, object] = {"num_packets": int(centers.shape[0]), "source": "custom"}
        elif auto_adapt_kappa:
            centers, kappa, stats = self.builder.build(inputs, targets)
        else:
            # 关闭自适应时退化为「圆均值 + 宽各向同性 κ」，仅用于消融对照
            u_i8, _v = canonicalize_unique_samples(
                torch.remainder(inputs.round(), MOD).to(torch.int8).to(self.device),
                targets.to(torch.float64).to(self.device),
            )
            centers = _circular_mean(u_i8.to(torch.float64)).unsqueeze(0)
            kappa = torch.full_like(centers, 9.7057)
            stats = {"num_packets": 1, "source": "isotropic_ablation"}
        layer = build_layer_from_rows(
            centers, kappa, dim=self.dim, eta=self.eta, num_oblique=0,
            ridge=float(self.ledger.ridge), device=str(self.device),
        )
        self.ledger.mount(str(layer_name), inputs, targets, candidate_layer=layer)
        self.layer_graphs[str(layer_name)] = (
            graph.copy() if graph is not None else DirectedSurfaceGraph()
        )
        self.layer_stats[str(layer_name)] = dict(stats)
        out = dict(stats)
        out["layer_name"] = str(layer_name)
        return out

    def unmount_layer(self, layer_name: str) -> bool:
        """卸载版本层（约束与图同时移除；候选原子留在池中由稀疏主求解器自动凋亡）。"""
        removed = self.ledger.unmount(str(layer_name))
        self.layer_graphs.pop(str(layer_name), None)
        self.layer_stats.pop(str(layer_name), None)
        return bool(removed)

    # ------------------------------------------------------------------ 编译
    def _rebuild_ledger_cold(self) -> None:
        r"""把全部活跃层搬到**全新冷载体**上（与历史无关的确定性重解）。

        `AtlasBlockLedger` 的增量编译是 warm-start 的：同一对象经历「挂载→卸载」后，
        缓冲区里残留上一轮的解，`compile()` 会从它出发迭代 ⇒ 场与冷启动结果相差 6.59
        （实测，`v231_minimal/report.json` 的 C4）。严格版本半格语义要求**卸载后逐 bit 复原**，
        因此这里显式重建一个空 ledger 并按 `chunk_id` 字典序重挂全部活跃层（零历史）。
        """
        chunks = dict(self.ledger.chunks)
        atoms = dict(self.ledger.chunk_atoms)
        self.ledger = AtlasBlockLedger(
            dim=self.dim, num_oblique=0, eta=self.eta,
            l1_group=float(self.ledger.l1_group), ridge=float(self.ledger.ridge),
            device=str(self.device),
        )
        for key in sorted(chunks.keys()):
            u, v = chunks[key]
            self.ledger.mount(key, u, v, candidate_layer=atoms.get(key))

    def compile(
        self,
        lambda_l1: Optional[float] = None,
        ridge: Optional[float] = None,
        cold_start: bool = False,
    ) -> Dict[str, object]:
        """Group-$L_1$ 凸编译 + Post-LASSO 无偏重解 + 精确 `TorusWavepacketAtlas` 图册。

        `cold_start=True` 先重建空载体（丢弃 warm-start 历史），用于「卸载后必须精确复原」的
        版本半格校验；默认 `False` 保留 $O(1)$ 增量缓存。
        """
        t0 = time.perf_counter()
        if lambda_l1 is not None:
            self.ledger.l1_group = float(lambda_l1)
        if ridge is not None:
            self.ledger.ridge = float(ridge)
        if cold_start:
            self._rebuild_ledger_cold()
        pool, diag = self.ledger.compile(
            prune_apoptosed=False, debiased_refit=True, refit_ridge=1e-12
        )
        self.pool = pool
        self.atlas = TorusWavepacketAtlas(
            pool, num_bins=int(self.ledger.num_bins),
            leaf_size=int(self.ledger.leaf_size),
            max_depth=int(self.ledger.max_depth), device=str(self.device),
        )
        m = int(pool.num_packets)
        norms = list(diag.get("atom_norms_exact") or [])
        alive = sum(1 for v in norms if float(v) > 0.0)
        self.diag = dict(diag)
        self.diag["alive_packets"] = int(alive)
        self.diag["apoptosis_ratio"] = (1.0 - float(alive) / float(m)) if m > 0 else 0.0
        self.diag["compile_wall_seconds"] = float(time.perf_counter() - t0)
        return dict(self.diag)

    # ------------------------------------------------------------------ 前向
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """$\Delta h$：走精确图册（零假阴性）。"""
        if self.atlas is None:
            raise RuntimeError("forward 需要先 compile()")
        return self.atlas.forward(h)

    def forward_dense(self, h: torch.Tensor) -> torch.Tensor:
        """$\Delta h$：走稠密全扫（精确等价性校验的唯一参照）。"""
        if self.pool is None:
            raise RuntimeError("forward_dense 需要先 compile()")
        return self.pool.forward(h)

    def energy(self, h: torch.Tensor, target_y: torch.Tensor) -> torch.Tensor:
        """统一变分能量 $E=\frac12\|\Phi(h)-y\|^2$（反演 / 辟谣 / E-M 引力的唯一目标）。"""
        h_t = h.unsqueeze(0) if h.dim() == 1 else h
        y_t = target_y.unsqueeze(0) if target_y.dim() == 1 else target_y
        diff = self.forward(h_t).to(torch.float64) - y_t.to(torch.float64)
        return 0.5 * (diff * diff).sum(dim=-1)

    def pick(self, h: torch.Tensor, cands: Sequence[str]) -> Tuple[str, float]:
        """在候选字符上取能量最小者（平局按字典序 ⇒ 确定性），返回 `(字符, 最小能量)`。"""
        if not cands:
            raise ValueError("pick 需要非空候选集")
        ordered = sorted(cands)
        codes = torch.stack([self.state_encoder.target_code(c) for c in ordered], dim=0)
        pred = self.forward(h.unsqueeze(0)).squeeze(0).to(torch.float64)
        energies = 0.5 * ((pred.unsqueeze(0) - codes) ** 2).sum(dim=-1)
        best = int(torch.argmin(energies).item())
        return str(ordered[best]), float(energies[best].item())

    # ------------------------------------------------------------------ 开口说话
    @staticmethod
    def _loop_detected(text: str, max_period: int = 8, repeat: int = 3) -> bool:
        """确定性循环检测：末尾某长度 1–8 的子串是否连续重复 ≥3 次。"""
        n = len(text)
        for period in range(1, int(max_period) + 1):
            if n < period * int(repeat):
                continue
            tail = text[n - period:]
            if all(
                text[n - period * (k + 1): n - period * k] == tail
                for k in range(int(repeat))
            ):
                return True
        return False

    def speak(
        self,
        prompt: str,
        max_chars: int = 80,
        bos: str = BOS,
        eos: str = EOS,
    ) -> Dict[str, object]:
        """只给提示前缀，逐字自主生成直到 `EOS` / 死路 / 上限（零采样、零随机、零回看）。"""
        graph = self.surface_graph
        _rows, (u_re, u_im) = self.state_encoder.encode_sequence(prompt, bos=bos)
        prev = prompt[-1] if prompt else bos
        out_chars: List[str] = []
        energies: List[float] = []
        stop_reason = "max_chars"
        for _ in range(int(max_chars)):
            cands = graph.successors(prev)
            if not cands:
                stop_reason = "dead_end"
                break
            h = (torch.atan2(u_im, u_re) % TWO_PI) * MOD_OVER_TWO_PI
            ch, energy = self.pick(h, cands)
            if ch == eos:
                stop_reason = "eos"
                break
            out_chars.append(ch)
            energies.append(float(energy))
            u_re, u_im, _h = self.state_encoder.step(u_re, u_im, prev, ch)
            prev = ch
            if self._loop_detected("".join(out_chars)):
                stop_reason = "loop"
                break
        text = "".join(out_chars)
        return {
            "generated_text": text,
            "stop_reason": stop_reason,
            "loop_detected": bool(stop_reason == "loop"),
            "num_chars": len(text),
            "mean_energy": (sum(energies) / len(energies)) if energies else 0.0,
        }

    # ------------------------------------------------------------------ Dropout 补全
    def complete_dropout(
        self,
        text: str,
        drop_indices: Sequence[int],
        bos: str = BOS,
        eos: str = EOS,
    ) -> Dict[str, object]:
        r"""左→右严格无偷看补全：挖空处用 $\mathrm{succ}(a)\cap\mathrm{pred}(b)$ 候选 + 场能量选字，
        再用**预测字**（而非真值）推进隐状态。"""
        graph = self.surface_graph
        drops = sorted({int(i) for i in drop_indices if 0 <= int(i) < len(text)})
        drop_set = set(drops)
        u_re, u_im = self.state_encoder.init_state()
        prev = bos
        recovered: List[str] = []
        hits = 0
        amb_total = 0
        amb_exact = 0
        blind_sum = 0.0
        cand_sizes: List[int] = []
        fallbacks = 0
        for i, ch in enumerate(text):
            if i not in drop_set:
                u_re, u_im, _h = self.state_encoder.step(u_re, u_im, prev, ch)
                prev = ch
                continue
            j = i + 1
            while j < len(text) and j in drop_set:
                j += 1
            if j < len(text):
                cands, used_fallback = graph.between(prev, text[j])
            else:
                cands, used_fallback = graph.successors(prev), True
            fallbacks += int(used_fallback)
            cand_sizes.append(len(cands))
            if not cands:
                pred = eos
            else:
                h = (torch.atan2(u_im, u_re) % TWO_PI) * MOD_OVER_TWO_PI
                pred, _e = self.pick(h, cands)
            recovered.append(pred)
            hits += int(pred == ch)
            blind_sum += 1.0 / float(max(1, len(cands)))
            if len(cands) >= 2:
                amb_total += 1
                amb_exact += int(pred == ch)
            u_re, u_im, _h = self.state_encoder.step(u_re, u_im, prev, pred)
            prev = pred
        n_drop = len(drops)
        return {
            "num_drop": n_drop,
            "exact_recovered": int(hits),
            "exact_rate": (float(hits) / float(n_drop)) if n_drop else 0.0,
            "graph_blind_expectation": (blind_sum / float(n_drop)) if n_drop else 0.0,
            "ambiguous_positions": int(amb_total),
            "ambiguous_exact_rate": (float(amb_exact) / float(amb_total)) if amb_total else 0.0,
            "mean_candidates": (sum(cand_sizes) / float(len(cand_sizes))) if cand_sizes else 0.0,
            "fallback_ratio": (float(fallbacks) / float(n_drop)) if n_drop else 0.0,
            "recovered": "".join(recovered),
        }





