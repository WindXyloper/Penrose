"""
Penrose v1.0 — Penrose Harness (`penrose_harness.py`)
=====================================================
流形块调度器、全息波包 I/O 换能总线（Holographic Wavepacket Transducer）、
硬件级三态总线分支控制器（分支 A 旋度静默闭环 / 分支 B 负散度坍缩吐字 / 分支 C 球面并行训练）
以及免清洗拖拽式 Kaczmarz 训练与自治森林演化引擎。
"""

import math
from enum import Enum
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from penrose_pmc import (
    D_BKP,
    BKP_NUM_HEADS,
    JET_NORMAL_ALPHA_STAR,
    JET_TANGENT_NORM_STAR,
    SIMPLEX_2_GEODESIC_PROJ,
    SIMPLEX_3_BARYCENTER_PROJ,
    AMBIENT_NOISE_FLOOR,
    GUMBEL_SINK_DIV_STAR,
    FUNNEL_RESONANCE_APERTURE,
    closed_form_gumbel_threshold,
    PMCMountMode,
    PMCRoutingConfig,
    PMCPackage,
    PMCManager,
    HelmholtzFieldDiagnostics,
)
from penrose_mpu import (
    PenroseMPUConfig,
    PenroseMPU,
    MPUStepOutput,
)


def build_walsh_hadamard_matrix(n: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """
    递归构造精确的 n x n 阶标准正交沃尔什-阿达玛矩阵 H_n in {-1/sqrt(n), +1/sqrt(n)}^{n x n}，
    满足 H_n^T @ H_n = I_n（0 可学习参数，任意两不同行内积严格为 0）。
    要求 n 为 2 的整次幂（如 256 或 2048）。
    """
    assert n > 0 and (n & (n - 1)) == 0, f"n={n} 必须为 2 的整次幂"
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    curr = 1
    while curr < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        curr *= 2
    return h / math.sqrt(float(n))


class BusBranchState(Enum):
    """Module 5 出口的硬件级三态总线分支状态"""
    BRANCH_A_INTERNAL_CURL_LOOP = "branch_a_curl_loop"      # 内部旋度闭环 / 无声推理潜航
    BRANCH_B_NEGATIVE_DIV_EMIT = "branch_b_sink_emit"       # 外部负散度坍缩 / 符号波包吐出
    BRANCH_C_PARALLEL_TRAINING = "branch_c_parallel_train"  # 球面 ResNet 并行训练态（零解码直算弦长 Loss）


class UnicodePhaseClass(Enum):
    """第一层零参数物理相变边界类别"""
    LATIN_ALNUM = 1     # 拉丁字母、数字、下划线 (a-z, A-Z, 0-9, _)
    CJK_IDEOGRAPH = 2   # CJK 表意文字连续流
    SYNTAX_PUNCT = 3    # 语法算子与标点边界 ({, }, :, ", (, ), ., 。, ， 等)
    WHITESPACE = 4      # 空白与控制符


class HolographicWavepacketTransducer(nn.Module):
    """
    Penrose Harness 外围 I/O 总线换能器（0 可学习参数）：
    1. 微观层面（2048 = 8 x 256 沃尔什-阿达玛正交谐波折叠 + 非阿贝尔位置相位旋转）：
       - 单字节 b in {0..255} 映射为 H_256 的第 b 行向量 h_256(b) in R^{256}（任意两不同字节内积恒为 0）；
       - 8 个 256 维谐波槽位配合非阿贝尔黄金角 Givens 相位旋转 R_pos^{(i)} 与全局 H_2048 混频：
             u^{(i)}(b^{(i)}) = H_2048 * R_pos^{(i)} * (e_{slot(i mod 8)} (x) h_256(b^{(i)}))
             q(tau) = (1 / sqrt(k)) * sum_{i=1}^k u^{(i)}(b^{(i)}) in S^{2047}
       - 解码时利用正交逆变换与公理 2 的 Gumbel 极值孔径阈值 tau_z*(256) 自动检测有效字节数 k，
         无需任何结束符或词表矩阵，100% 零串扰还原 UTF-8 字节流！
    2. 宏观层面（双层物理相变 + PMC 负散度漏斗动态捕获）：
       - 第一层物理相变门自动切开 JSON/代码格式符（如 `{text: "`）；
       - 第二层实时试探 PMC 负散度吸引盆，将多字词自动吸入同一个 2048 维波包漏斗。
    """

    def __init__(self, max_bytes_per_packet: int = 16, device: torch.device = torch.device("cpu")) -> None:
        super().__init__()
        self.max_slots = int(max_bytes_per_packet)
        self.num_base_channels = 8
        self.channel_dim = 256
        assert self.num_base_channels * self.channel_dim == D_BKP

        # 1. 构造 256x256 单字节正交阿达玛基 H_256 与 8x8 谐波槽位混频阿达玛基 H_8
        #    注：H_2048 = H_8 (x) H_256，使用克罗内克结构可在 O(d) 内完成全局 2048 维全息混频！
        h_256 = build_walsh_hadamard_matrix(256, device=device)  # (256, 256)
        h_8 = build_walsh_hadamard_matrix(8, device=device)      # (8, 8)
        self.register_buffer("h_256", h_256, persistent=False)
        self.register_buffer("h_8", h_8, persistent=False)

        # 2. 构造非阿贝尔位置相位旋转算子 R_pos^{(i)}（当字节数超过 8 时通过黄金角正交 Givens 旋转区分周期）
        #    每个槽位 i in [0, max_slots) 在 128 对二维平面上施加黄金角 theta_i = (i // 8) * pi * (sqrt(5)-1)/2
        golden_angle = math.pi * (math.sqrt(5.0) - 1.0) * 0.5
        cos_list, sin_list = [], []
        for slot_i in range(self.max_slots):
            cycle = slot_i // 8
            if cycle == 0:
                cos_list.append(torch.ones(128, dtype=torch.float32, device=device))
                sin_list.append(torch.zeros(128, dtype=torch.float32, device=device))
            else:
                freq = torch.arange(1, 129, dtype=torch.float32, device=device) * golden_angle * float(cycle)
                cos_list.append(torch.cos(freq))
                sin_list.append(torch.sin(freq))
        self.register_buffer("pos_cos", torch.stack(cos_list, dim=0), persistent=False)  # (max_slots, 128)
        self.register_buffer("pos_sin", torch.stack(sin_list, dim=0), persistent=False)  # (max_slots, 128)

        # 3. 公理 2：256 维正交字节基的 Gumbel 极值噪声孔径阈值
        #    随机单位向量在 256 个正交基上的最大投影标准差为 1/sqrt(256) = 1/16，
        #    故信噪比门限为 tau_slot* = tau_z*(256) / sqrt(256) ≈ 3.405 / 16 ≈ 0.2128
        self.gumbel_tau_256: float = closed_form_gumbel_threshold(256.0) / math.sqrt(float(D_BKP))


    @staticmethod
    def _apply_givens_256(vec_256: torch.Tensor, cos_128: torch.Tensor, sin_128: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        x1 = vec_256[..., :128]
        x2 = vec_256[..., 128:]
        if not inverse:
            y1 = x1 * cos_128 - x2 * sin_128
            y2 = x2 * cos_128 + x1 * sin_128
        else:
            y1 = x1 * cos_128 + x2 * sin_128
            y2 = x2 * cos_128 - x1 * sin_128
        return torch.cat([y1, y2], dim=-1)

    @torch.no_grad()
    def slot_unit_vector(self, slot_idx: int, byte_val: int) -> torch.Tensor:
        """
        构造第 slot_idx 个字节槽位取字节值 byte_val in {0..255} 时的 2048 维单位基向量 u^{(i)}(b)：
            u^{(i)}(b) = (H_8 (x) I_256) * (e_{slot mod 8} (x) R_pos^{(i)} h_256(b)) in S^{2047}
        因为 H_8 的每一列元素全为 ±1/sqrt(8)，该字节的能量严格均匀铺满全部 8 个 256 维注意力头！
        """
        b_idx = int(byte_val) & 0xFF
        s_idx = int(slot_idx) % self.max_slots
        ch = s_idx % 8
        h_vec = self.h_256[b_idx]  # (256,)
        rot_vec = self._apply_givens_256(h_vec, self.pos_cos[s_idx], self.pos_sin[s_idx], inverse=False)
        # 外积乘上 H_8 的第 ch 行，使 256 维谐波均匀分布到 8 个头 (8, 256) -> (2048,)
        h8_row = self.h_8[ch].unsqueeze(-1)  # (8, 1)
        u_2048 = (h8_row * rot_vec.unsqueeze(0)).reshape(D_BKP)
        return u_2048

    @staticmethod
    def _decorrelate_utf8_3byte(raw_bytes: bytes) -> bytes:
        """
        字符内奇素数仿射异或双射雪崩变换（Bijective Codepoint Avalanche Mixing，对应 `洞见.md` 能指任意性公理）：
        - 严格限定在 CJK 汉字首字节子空间 (0xE4 <= b0 <= 0xE9，绝不跨入 0xEA..0xEC 韩文区)，
          以最低位字节 x2 in Z_64 为雪崩源向上级联奇素数乘法异或双射，消灭 64 字块前缀伪相关。
        """
        out = bytearray(raw_bytes)
        n = len(out)
        i = 0
        while i + 2 < n:
            b0, b1, b2 = out[i], out[i + 1], out[i + 2]
            if (0xE4 <= b0 <= 0xE9) and (0x80 <= b1 <= 0xBF) and (0x80 <= b2 <= 0xBF):
                x0 = b0 - 0xE4
                x1 = b1 & 0x3F
                x2 = b2 & 0x3F
                y2 = x2
                y1 = (x1 ^ ((43 * y2 + 19) & 0x3F)) & 0x3F
                y0 = (x0 + 5 * y1 + 3 * y2 + 1) % 6
                out[i] = 0xE4 + y0
                out[i + 1] = 0x80 | y1
                out[i + 2] = 0x80 | y2
                i += 3
            else:
                i += 1
        return bytes(out)

    @staticmethod
    def _recorrelate_utf8_3byte(dec_bytes: bytearray) -> bytes:
        out = bytearray(dec_bytes)
        n = len(out)
        i = 0
        while i + 2 < n:
            b0, b1, b2 = out[i], out[i + 1], out[i + 2]
            if (0xE4 <= b0 <= 0xE9) and (0x80 <= b1 <= 0xBF) and (0x80 <= b2 <= 0xBF):
                y0 = b0 - 0xE4
                y1 = b1 & 0x3F
                y2 = b2 & 0x3F
                x2 = y2
                x1 = (y1 ^ ((43 * y2 + 19) & 0x3F)) & 0x3F
                x0 = (y0 - 5 * y1 - 3 * y2 - 1) % 6
                out[i] = 0xE4 + x0
                out[i + 1] = 0x80 | x1
                out[i + 2] = 0x80 | x2
                i += 3
            else:
                i += 1
        return bytes(out)

    @torch.no_grad()
    def encode_bytes_to_wavepacket(self, raw_bytes: bytes) -> torch.Tensor:
        """
        将 1 ~ k 个 UTF-8 字节无损正交折叠为单个 2048 维球面单位波包向量：
            q(tau) = Normalize( sum_{i=1}^k u^{(i)}(b^{(i)}) ) in S^{2047}
        """
        dev = self.h_256.device
        if len(raw_bytes) == 0:
            return self.slot_unit_vector(0, 0)
        decorr = self._decorrelate_utf8_3byte(raw_bytes)
        k = min(len(decorr), self.max_slots)
        acc = torch.zeros(D_BKP, dtype=torch.float32, device=dev)
        for i in range(k):
            acc = acc + self.slot_unit_vector(i, decorr[i])
        return F.normalize(acc, dim=-1)

    @torch.no_grad()
    def encode_string_to_wavepacket(self, text: str) -> torch.Tensor:
        return self.encode_bytes_to_wavepacket(text.encode("utf-8"))

    @torch.no_grad()
    def decode_wavepacket_to_bytes(self, q_vec: torch.Tensor) -> Tuple[bytes, List[float]]:
        """
        全息逆变换直接解码（0 参数，无需 LM Head 词表，无需结束符）：
        对 q_vec in S^{2047} 先左乘 H_8^T 解混频还原 8 个正交谐波通道，
        再对每个位置槽位 i 施加逆 Givens 旋转与 H_256^T 内积，
        用公理 2 的 Gumbel 极值孔径阈值 tau_z*(256) 自动检测有效字节长度 k！
        """
        q_unit = F.normalize(q_vec.detach().float().view(D_BKP), dim=-1)
        # 1. H_8^T 解混频: (8, 8) @ (8, 256) -> (8, 256)
        q_channels = torch.matmul(self.h_8.t(), q_unit.view(8, 256))

        decoded_bytes = bytearray()
        slot_peaks: List[float] = []

        # 公理 2 闭式自适应孔径：满载波包最低有效槽位振幅为 1/sqrt(max_slots) = 0.25，
        # 空槽位背景极值噪声上确界为 tau_z*(256)/sqrt(2048) ≈ 0.07525，取两者精确算术中点 (零经验魔数)
        min_signal_amp = 1.0 / math.sqrt(float(self.max_slots))
        tau_aperture = 0.5 * (min_signal_amp + self.gumbel_tau_256)

        expected_cont = 0
        char_start_idx = 0
        lead_byte = 0
        first_cont = False

        for i in range(self.max_slots):
            ch = i % 8
            ch_vec = q_channels[ch]
            # 逆相位旋转 R_pos^{(i)T}
            unrot_vec = self._apply_givens_256(ch_vec, self.pos_cos[i], self.pos_sin[i], inverse=True)
            # 在 256 个正交字节基上的投影响应: (256,)
            scores = torch.matmul(self.h_256, unrot_vec)

            # UTF-8 协议合法字节子空间正交投影掩码（零超参有限状态机，彻底消除 0xFFFD 乱码）
            valid_mask = torch.zeros(256, dtype=torch.bool, device=scores.device)
            rem_slots = self.max_slots - i
            if expected_cont == 0:
                valid_mask[0x00:0x80] = True
                if rem_slots >= 2:
                    valid_mask[0xC2:0xE0] = True
                if rem_slots >= 3:
                    valid_mask[0xE0:0xF0] = True
                if rem_slots >= 4:
                    valid_mask[0xF0:0xF5] = True
            else:
                if first_cont:
                    if lead_byte == 0xE0:
                        valid_mask[0xA0:0xC0] = True
                    elif lead_byte == 0xED:
                        valid_mask[0x80:0xA0] = True
                    elif lead_byte == 0xF0:
                        valid_mask[0x90:0xC0] = True
                    elif lead_byte == 0xF4:
                        valid_mask[0x80:0x90] = True
                    else:
                        valid_mask[0x80:0xC0] = True
                else:
                    valid_mask[0x80:0xC0] = True

            masked_scores = scores.masked_fill(~valid_mask, -1e9)
            max_val, best_b = torch.max(masked_scores, dim=-1)
            peak = float(max_val.item())
            b_val = int(best_b.item())

            if expected_cont == 0 and peak < tau_aperture:
                break
            if expected_cont > 0 and peak < self.gumbel_tau_256 * 0.5:
                # 若多字节字符中途能量坍缩，截断未闭合残片并终止
                del decoded_bytes[char_start_idx:]
                del slot_peaks[char_start_idx:]
                break

            if expected_cont == 0:
                char_start_idx = len(decoded_bytes)
                lead_byte = b_val
                if 0xC2 <= b_val <= 0xDF:
                    expected_cont = 1
                    first_cont = True
                elif 0xE0 <= b_val <= 0xEF:
                    expected_cont = 2
                    first_cont = True
                elif 0xF0 <= b_val <= 0xF4:
                    expected_cont = 3
                    first_cont = True
            else:
                expected_cont -= 1
                first_cont = False

            decoded_bytes.append(b_val)
            slot_peaks.append(peak)
            # 从该通道减去已解码出的正交分量，确保后续超过 8 字节的黄金角移相层无残留干扰
            q_channels[ch] = q_channels[ch] - peak * self._apply_givens_256(
                self.h_256[b_val], self.pos_cos[i], self.pos_sin[i], inverse=False
            )

        if expected_cont > 0:
            del decoded_bytes[char_start_idx:]
            del slot_peaks[char_start_idx:]

        return self._recorrelate_utf8_3byte(decoded_bytes), slot_peaks

    @torch.no_grad()
    def decode_wavepacket_to_string(self, q_vec: torch.Tensor) -> str:
        raw_b, _ = self.decode_wavepacket_to_bytes(q_vec)
        return raw_b.decode("utf-8", errors="replace")

    @staticmethod
    def classify_char_phase(ch: str) -> UnicodePhaseClass:
        """第一层零参数物理相变边界分类器"""
        if not ch:
            return UnicodePhaseClass.WHITESPACE
        code = ord(ch)
        if ch.isspace():
            return UnicodePhaseClass.WHITESPACE
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch == "_":
            return UnicodePhaseClass.LATIN_ALNUM
        # CJK 统一表意文字及扩展区
        if (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF) or (0x3040 <= code <= 0x30FF):
            return UnicodePhaseClass.CJK_IDEOGRAPH
        return UnicodePhaseClass.SYNTAX_PUNCT

    @torch.no_grad()
    def _probe_negative_divergence_funnel(
        self,
        candidate_text: str,
        pmc_manager: Optional[PMCManager],
    ) -> Tuple[bool, float, torch.Tensor]:
        """
        第二层：试探合成波包 `q_acc(candidate_text)` 是否落入 PMC 中的负散度吸引盆（Attractor Basin）。
        返回: (is_captured, div_v_value, q_wavepacket)
        """
        q_cand = self.encode_string_to_wavepacket(candidate_text)
        if pmc_manager is None or len(pmc_manager.mounted_packages) == 0:
            return False, 0.0, q_cand

        diag = pmc_manager.query_with_helmholtz_diagnostics(q_cand.view(1, 1, D_BKP))
        max_res = float(diag.max_resonance.item())
        div_val = float(diag.div_v.item())
        # 闭式漏斗捕获判据：共振强度跨过几何中点孔径 0.5*(1 + 1/sqrt(2)) ≈ 0.8536，且散度低于冈贝尔负散度门限 -tau_z*(8)/sqrt(2048)
        is_captured = (max_res > FUNNEL_RESONANCE_APERTURE) and (div_val < GUMBEL_SINK_DIV_STAR)
        effective_div = div_val if is_captured else 0.0
        return is_captured, effective_div, q_cand

    @torch.no_grad()
    def segment_text_to_wavepackets(
        self,
        text: str,
        pmc_manager: Optional[PMCManager] = None,
    ) -> Tuple[torch.Tensor, List[str]]:
        """
        双层负散度漏斗流式切分器：
        将任意原始文本（包括带 `{text: "..."}` 外壳的脏数据、中英混排或代码）
        切分为 2048 维单位球面波包序列 `q(1), q(2), ..., q(T) in S^{2047}` 与对应的表面字符串块列表。

        1. 第一层（零参数物理相变边界）：
           - 跨物理相态或遇到语法标点时自动封口；
           - 例如 `{text: "这是一段训练语料。"}` 的前导格式符自动被隔离为独立前导波包 `["{", "text", ": \""]`，
             100% 不会混入正文波包！
        2. 第二层（PMC 负散度漏斗动态捕获）：
           - 对连续 CJK 字符流，递推试探 `c_1 -> c_1 c_2 -> c_1 c_2 c_3` 是否掉入 PMC 的负散度汇点；
           - 若 `PMC` 已凝结出 `"训练"`、`"语料"` 的负散度数据微专家，则自动将其锁进同一个波包漏斗；
           - 在第 0 步冷启动空白流形期，自动退化为单字波包，待负散度微专家结晶后自动升级为复合词波包！
        """
        dev = self.h_256.device
        if not text:
            q_empty = self.encode_bytes_to_wavepacket(b"").unsqueeze(0)
            return q_empty, [""]

        # 第一层：按物理相变切出初级块
        raw_runs: List[Tuple[UnicodePhaseClass, str]] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            ph = self.classify_char_phase(ch)
            if ph == UnicodePhaseClass.SYNTAX_PUNCT:
                # 连续的 `: "` 或 `": "` 作为格式分隔块或单标点块
                if ch == ":" and i + 2 < n and text[i + 1] == " " and text[i + 2] == '"':
                    raw_runs.append((ph, text[i : i + 3]))
                    i += 3
                    continue
                raw_runs.append((ph, ch))
                i += 1
            elif ph == UnicodePhaseClass.WHITESPACE:
                j = i + 1
                while j < n and self.classify_char_phase(text[j]) == UnicodePhaseClass.WHITESPACE:
                    j += 1
                # 纯空格若夹在英文单词间则作为相变分隔符跳过，换行符保留为控制波包
                ws_chunk = text[i:j]
                if "\n" in ws_chunk:
                    raw_runs.append((ph, "\n"))
                i = j
            else:
                j = i + 1
                while j < n and self.classify_char_phase(text[j]) == ph:
                    j += 1
                raw_runs.append((ph, text[i:j]))
                i = j

        wavepackets: List[torch.Tensor] = []
        chunks_out: List[str] = []

        # 第二层：对每个相态块执行字节容量封顶或 CJK 负散度漏斗动态捕获
        for ph, run_str in raw_runs:
            if ph != UnicodePhaseClass.CJK_IDEOGRAPH:
                # 拉丁单词/标识符/标点：按 max_slots 字节上限打包为波包
                b_run = run_str.encode("utf-8")
                for s_idx in range(0, len(b_run), self.max_slots):
                    sub_b = b_run[s_idx : s_idx + self.max_slots]
                    sub_s = sub_b.decode("utf-8", errors="ignore")
                    if sub_s:
                        wavepackets.append(self.encode_bytes_to_wavepacket(sub_b))
                        chunks_out.append(sub_s)
            else:
                # CJK 连续字符流：实时试探 PMC 负散度吸引盆漏斗（遵循 H_8 正交通道上限：最多 2 个汉字 = 6 字节 <= 8 通道，100% 零回卷串扰）
                pos = 0
                m_len = len(run_str)
                max_k_cap = max(1, min(2, self.num_base_channels // 3))
                cand_cache: Dict[str, Tuple[bool, float, torch.Tensor]] = {}
                if pmc_manager is not None and len(pmc_manager.mounted_packages) > 0 and m_len > 0:
                    unique_cands: List[str] = []
                    seen_cands = set()
                    for p_i in range(m_len):
                        for k_i in range(1, min(max_k_cap, m_len - p_i) + 1):
                            cs = run_str[p_i : p_i + k_i]
                            if cs not in seen_cands:
                                seen_cands.add(cs)
                                unique_cands.append(cs)
                    q_batch = torch.stack([self.encode_string_to_wavepacket(cs) for cs in unique_cands], dim=0)
                    diag_b = pmc_manager.query_with_helmholtz_diagnostics(q_batch.unsqueeze(1))
                    res_list = diag_b.max_resonance.reshape(-1).tolist()
                    div_list = diag_b.div_v.reshape(-1).tolist()
                    for idx_c, cs in enumerate(unique_cands):
                        cap_c = (res_list[idx_c] > FUNNEL_RESONANCE_APERTURE) and (div_list[idx_c] < GUMBEL_SINK_DIV_STAR)
                        eff_d = float(div_list[idx_c]) if cap_c else 0.0
                        cand_cache[cs] = (cap_c, eff_d, q_batch[idx_c])

                while pos < m_len:
                    best_str = run_str[pos]
                    if best_str in cand_cache:
                        _, curr_div, best_q = cand_cache[best_str]
                    else:
                        best_q = self.encode_string_to_wavepacket(best_str)
                        _, curr_div, _ = self._probe_negative_divergence_funnel(best_str, pmc_manager)

                    max_cjk_chars = min(max_k_cap, m_len - pos)
                    for k_try in range(2, max_cjk_chars + 1):
                        cand_str = run_str[pos : pos + k_try]
                        if cand_str in cand_cache:
                            captured, cand_div, cand_q = cand_cache[cand_str]
                        else:
                            captured, cand_div, cand_q = self._probe_negative_divergence_funnel(cand_str, pmc_manager)
                        if captured and cand_div < curr_div:
                            best_str = cand_str
                            best_q = cand_q
                            curr_div = cand_div
                        else:
                            break

                    wavepackets.append(best_q)
                    chunks_out.append(best_str)
                    pos += len(best_str)

        if len(wavepackets) == 0:
            q_empty = self.encode_bytes_to_wavepacket(b"").unsqueeze(0)
            return q_empty, [""]

        return torch.stack(wavepackets, dim=0).to(dev), chunks_out


class PenroseHarness(nn.Module):
    """
    Penrose v1.0 顶层运行时调度系统（Penrose Harness）：
    统一管理 `PenroseMPU`（纯球面状态推进器）、`PMCManager`（同质微专家流形块森林）与
    `HolographicWavepacketTransducer`（外围 I/O 换能总线），实现：
    1. Module 5 出口的硬件级三态总线分支（分支 A 内部旋度闭环 / 分支 B 外部负散度坍缩吐字 / 分支 C 球面并行训练）；
    2. 免清洗拖拽式训练（`drag_and_drop_ingest`）：支持带 `{text: "..."}` 等脏外壳文档零清洗拖入、
       无 AdamW 的 Kaczmarz + 罗德里格斯测地线单步锁死；
    3. 冷启动向心凝聚成词（`nucleate_composite_word_sink`）：在合成波包坐标处自动结晶出负散度数据微专家；
    4. 自治森林四大拓扑算子巡检（`Auto-Mitosis`, `Auto-Expand`, `Auto-Split`, `Auto-Merge`）。
    """

    def __init__(
        self,
        mpu: Optional[PenroseMPU] = None,
        pmc_manager: Optional[PMCManager] = None,
        auto_evolve_interval: int = 5,
        default_grid_k: int = 64,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        super().__init__()
        self.device = device
        self.mpu = (mpu or PenroseMPU()).to(device)
        self.pmc_manager = pmc_manager or PMCManager(device=device)
        self.transducer = HolographicWavepacketTransducer(device=device)
        self.manifold_step: int = 0
        self.auto_evolve_interval: int = max(1, int(auto_evolve_interval))

        # 确保至少挂载一颗可写工作区流形块 Workspace.pmc
        if len(self.pmc_manager.mounted_packages) == 0:
            ws_pkg = PMCPackage(
                pkg_id="Workspace.pmc",
                grid_k=int(default_grid_k),
                mount_mode=PMCMountMode.RW_SHARED,
                is_base_pkg=True,
                device=device,
            )
            self.pmc_manager.mount_package(ws_pkg, pin_to_l1=True)

    @torch.no_grad()
    def nucleate_composite_word_sink(
        self,
        word_str: str,
        next_word_str: Optional[str] = None,
        sink_strength: float = JET_NORMAL_ALPHA_STAR,
        head_word_str: Optional[str] = None,
        tail_word_str: Optional[str] = None,
    ) -> int:
        """
        冷启动与流形生长闭环算子（Negative-Divergence Sink Nucleation + 首尾流线指针继承 Copy-on-Nucleation）：
        1. 主体坐标正交：在合成波包坐标 `q(word_str)` 处结晶出一个负散度微专家（满足 <u_m, v_m> < 0，即 div V < 0）；
        2. 边界流线继承（对应 `洞见.md` 第三道屏障）：
           - 新复合词微专家 e(w1+w2) 自动继承尾字微专家 e(w2) 的下游 `stream_next_ptr` 出口指针与切向推力；
           - 原先指向首字微专家 e(w1) 的上游微专家自动增加一条指向 e(w1+w2) 的 `stream_next_ptr` 入口指针！
        """
        pkg = self.pmc_manager.get_writable_package()
        if pkg is None:
            return -1

        already_cap, _, q_word = self.transducer._probe_negative_divergence_funnel(word_str, self.pmc_manager)
        if already_cap:
            return -1
        q_word = q_word.to(self.device)

        k_grid = pkg.grid_k
        act_2d = (pkg.scales[:, 1] > 1e-6).view(k_grid, k_grid)

        # 散度张开词边界截断 (对应 `洞见.md` 第一道屏障):
        # 若首字 head_word_str 所在概念行已发生多义分叉 (激活列数 > 1) 或流线后继数 > 1，代表此处散度张开 (div V >= 0)，严禁跨界粘连！
        head_eid = -1
        tail_eid = -1
        if (head_word_str or tail_word_str) and bool(act_2d.any()):
            act_eids = torch.nonzero(act_2d.view(-1), as_tuple=False).squeeze(-1)
            u_act, _ = pkg.dequantize_expert_uv(act_eids)
            u_unit = F.normalize(u_act.float(), dim=-1)
            if head_word_str:
                q_head = self.transducer.encode_string_to_wavepacket(head_word_str).to(self.device).view(1, D_BKP)
                q1_h, q2_h = self.pmc_manager._standardize_subqueries(q_head, update_center=False)
                qs_h = F.normalize(torch.stack([q1_h, q2_h], dim=2).reshape(1, D_BKP).float(), dim=-1)
                sim_h, pos_h = torch.matmul(qs_h, u_unit.t()).squeeze(0).max(dim=-1)
                if float(sim_h.item()) >= SIMPLEX_3_BARYCENTER_PROJ:
                    head_eid = int(act_eids[pos_h].item())
                    r_head = head_eid // k_grid
                    valid_next_cnt = int((pkg.stream_next_ptr[head_eid] >= 0).sum().item())
                    if valid_next_cnt > 1:
                        return -1
            if tail_word_str:
                q_tail = self.transducer.encode_string_to_wavepacket(tail_word_str).to(self.device).view(1, D_BKP)
                q1_t, q2_t = self.pmc_manager._standardize_subqueries(q_tail, update_center=False)
                qs_t = F.normalize(torch.stack([q1_t, q2_t], dim=2).reshape(1, D_BKP).float(), dim=-1)
                sim_t, pos_t = torch.matmul(qs_t, u_unit.t()).squeeze(0).max(dim=-1)
                if float(sim_t.item()) >= SIMPLEX_3_BARYCENTER_PROJ:
                    tail_eid = int(act_eids[pos_t].item())

        # 纯法向中立词法汇点：使所有经过该复合词的句法轨迹完全对称地通过 Auto-Mitosis 分裂至伴随列 (c_1, c_2, ...)，
        # 绝不偏袒首次成核时的单个下文，且在 snap_to_manifold_attractor 中由 v_perp_norms <= 1e-5 自动正交滤除！
        v_sink = (-float(sink_strength) * q_word) * math.sqrt(float(D_BKP))

        empty_rows = torch.nonzero(~act_2d.any(dim=1), as_tuple=False).squeeze(-1)
        empty_cols = torch.nonzero(~act_2d.any(dim=0), as_tuple=False).squeeze(-1)
        if empty_rows.numel() > 0 and empty_cols.numel() > 0:
            r_idx = int(empty_rows[0].item())
            c_idx = int(empty_cols[0].item())
            eid = r_idx * k_grid + c_idx
            q1_w, q2_w = self.pmc_manager._standardize_subqueries(q_word.view(1, D_BKP), update_center=False)
            pkg.u_codebook.data[:, r_idx, :] = F.normalize(q1_w[0], dim=-1)
            pkg.v_codebook.data[:, c_idx, :] = F.normalize(q2_w[0], dim=-1)
        else:
            q1_w, q2_w = self.pmc_manager._standardize_subqueries(q_word.view(1, D_BKP), update_center=False)
            u_cb, _ = pkg.normalized_codebooks()
            su = torch.einsum("nhd,hkd->nhk", F.normalize(q1_w.float(), dim=-1), u_cb.float()).mean(dim=1).squeeze(0)
            row_has_empty = (~act_2d).any(dim=1)
            if bool(row_has_empty.any()):
                r_idx = int(su.masked_fill(~row_has_empty, -1e9).argmax().item())
                avail_c = torch.nonzero(~act_2d[r_idx], as_tuple=False).squeeze(-1)
                c_idx = int(avail_c[0].item())
                eid = r_idx * k_grid + c_idx
                if empty_cols.numel() > 0:
                    c_idx = int(empty_cols[0].item())
                    eid = r_idx * k_grid + c_idx
                    pkg.v_codebook.data[:, c_idx, :] = F.normalize(q2_w[0], dim=-1)
            else:
                eid = 0
                r_idx, c_idx = 0, 0

        pkg._u_cb_norm_cache = None
        pkg._v_cb_norm_cache = None
        pkg.quantize_write_expert_page(eid, q_word, v_sink, hit_increment=1.0, purity_val=1.0)

        if tail_eid >= 0 and tail_eid < pkg.num_experts:
            pkg.stream_next_ptr[eid].copy_(pkg.stream_next_ptr[tail_eid])
        if head_eid >= 0 and head_eid < pkg.num_experts:
            up_eids = torch.nonzero((pkg.stream_next_ptr == head_eid).any(dim=-1), as_tuple=False).squeeze(-1)
            if up_eids.numel() > 0:
                pkg.record_streamline_transition(up_eids, torch.full_like(up_eids, eid))

        self.pmc_manager.vram_cache.invalidate_or_refresh(pkg, torch.tensor([eid], device=self.device, dtype=torch.long))
        return eid

    @torch.no_grad()
    def step_tri_state_bus(
        self,
        q_curr: torch.Tensor,
        q_prev: Optional[torch.Tensor] = None,
        max_internal_curl_ticks: int = BKP_NUM_HEADS,
        sink_div_threshold: float = -AMBIENT_NOISE_FLOOR,
    ) -> Dict[str, Any]:
        """
        Module 5 出口的硬件级三态总线分支执行器（用于推理与自治状态机演进）：
        - 分支 A（内部旋度闭环 / 隐式思考）：
          当 div V(q(tau+1)) > sink_div_threshold 且旋度 eta_curl 占优时，
          q(tau+1) 不经过任何解码器，直接经内部高速旁路跳回 Module 1 入口继续空转推进！
        - 分支 B（外部负散度坍缩 / 符号吐出）：
          一旦状态滑入负散度概念汇点（div V <= sink_div_threshold 或达到最大内部旋度步数），
          Harness 读取 q(tau+1)，执行零参数逆阿达玛变换一次性还原出 UTF-8 字节流！
        """
        self.mpu.eval()
        curr = q_curr.to(self.device)
        if curr.dim() == 1:
            curr = curr.view(1, 1, D_BKP)
        elif curr.dim() == 2:
            curr = curr.unsqueeze(0)

        prev = q_prev.to(self.device) if q_prev is not None else curr[:, :1, :]
        if prev.dim() == 1:
            prev = prev.view(1, 1, D_BKP)
        elif prev.dim() == 2:
            prev = prev.unsqueeze(0)

        branch_trace: List[str] = []
        div_trace: List[float] = []
        curl_trace: List[float] = []

        q_out = curr[:, -1:, :]
        for tick in range(max(1, int(max_internal_curl_ticks))):
            step_res = self.mpu(curr, q_prev=prev, pmc_manager=self.pmc_manager)
            q_out = step_res.q_next[:, -1:, :]
            div_last = float(step_res.helmholtz_diag.div_v[:, -1].mean().item())
            curl_last = float(step_res.helmholtz_diag.eta_curl[:, -1].mean().item())
            div_trace.append(div_last)
            curl_trace.append(curl_last)

            if div_last <= float(sink_div_threshold) or tick == max_internal_curl_ticks - 1:
                # 触发分支 B：落入负散度概念汇点，执行外围全息逆变换吐出符号
                branch_trace.append(BusBranchState.BRANCH_B_NEGATIVE_DIV_EMIT.value)
                break
            else:
                # 触发分支 A：内部高旋度无散流，不解码直接跳回 Module 1 入口！
                branch_trace.append(BusBranchState.BRANCH_A_INTERNAL_CURL_LOOP.value)
                curr = torch.cat([curr, q_out], dim=1)
                prev = torch.cat([curr[:, :1, :], curr[:, :-1, :]], dim=1)

        emitted_str = self.transducer.decode_wavepacket_to_string(q_out.squeeze())
        return {
            "q_final": q_out.squeeze(0).squeeze(0),
            "emitted_text": emitted_str,
            "internal_curl_ticks": len(branch_trace),
            "branch_trace": branch_trace,
            "div_trace": div_trace,
            "curl_trace": curl_trace,
        }

    @torch.no_grad()
    def compute_trajectory_waist_states(
        self,
        q_seq: torch.Tensor,
        arc_reset_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        局部密切单纯形轨迹积分链（`洞见2.md` 定理一：Osculating Simplex + 切锥曲率正交卸载）：
        - 返回第 tau 拍的「闭合弧段积分态」 Gamma(tau) = Normalize( sum_{k in 当前闭合弧段} q(k) )
          在 GPU 上一次性张量算完（0 Python 循环，O(1) 延迟），作为 q(tau) 的前驱态 q_prev；
        - 弧段以「负散度汇点 / 句末终止标点」为唯一合法闭合边界（arc_reset_mask[i]=True 表示第 i 拍开启新弧段）：
          前一段闭合弧段整条卸载至已压印的 0-Jet `Context.pmc`，局部切基准正交重置为新弧段起点，
          于是跨句语境绝不通过累加渗透到下一句（长程 O(1/sqrt(tau)) 热寂稀释被弧段边界截断）。
        - 1-Jet 切向速度 dq(tau) = Gamma(tau-1) - <q(tau), Gamma(tau-1)> q(tau) 因此是
          「当前闭合弧段积分态在 T_{q(tau)}S^{2047} 上的正交投影（严格 ⊥ q(tau)）」，天然携带本句主语前缀以区分同尾不同句。
        - 严格不采用「逐步正交破缺即重置」的变体：相邻中文波包在 2048 维阿达玛基下近乎正交
          (<q(tau), q(tau-1)> ~ 0)，逐步重置会让 q_prev 退化为仅紧邻单字，使 dq(tau) -> q(tau-1)
          （两处同字分叉的切向余弦 ~1），从而彻底丢失长程前缀判别力
          （实测 `青鸾…昆仑` 与 `万象归宗…昆仑` 的前缀余弦 0.5937 会塌陷到 ~0.98）。
          故正交卸载只允许发生在弧段闭合的汇点上，绝不发生在弧段内部的字符步上。
        """
        q_flat = F.normalize(q_seq.detach().to(self.device).float().reshape(-1, D_BKP), dim=-1)
        n_step = q_flat.size(0)
        if n_step <= 1:
            return q_flat
        cum_all = torch.cumsum(q_flat, dim=0)
        if arc_reset_mask is None or not bool(arc_reset_mask.any()):
            return F.normalize(cum_all, dim=-1)
        # 分段 cumsum 闭式张量化：waist(t) = cum_all(t) - cum_all(seg_start(t) - 1)，零 Python 循环
        mask = torch.zeros(n_step, dtype=torch.bool, device=self.device)
        src = arc_reset_mask.detach().to(self.device, torch.bool).reshape(-1)[:n_step]
        mask[: src.numel()] = src
        mask[0] = True
        seg_id = torch.cumsum(mask.long(), dim=0) - 1
        starts = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        seg_start = starts[seg_id]
        prev_idx = (seg_start - 1).clamp(min=0)
        offset = torch.where(
            (seg_start > 0).unsqueeze(-1),
            cum_all[prev_idx],
            torch.zeros_like(cum_all),
        )
        return F.normalize(cum_all - offset, dim=-1)

    @staticmethod
    def compute_sentence_arc_reset_mask(chunks: List[str], n_step: int) -> Optional[torch.Tensor]:
        """
        `洞见2.md` 定理一的弧段闭合边界构造器：句末终止标点（负散度汇点）之后开启新闭合弧段。
        返回长度 n_step 的布尔掩码（True = 该拍开启新弧段）；单句文本返回 None（与全序列累加严格等价，零回归）。
        """
        if n_step <= 1 or not chunks:
            return None
        terminal_punct = ("。", "！", "？", ".", "!", "?", "\n")
        mask = torch.zeros(n_step, dtype=torch.bool)
        for i in range(1, min(n_step, len(chunks))):
            if any(str(chunks[i - 1]).endswith(p) for p in terminal_punct):
                mask[i] = True
        if not bool(mask.any()):
            return None
        return mask

    @torch.no_grad()
    def snap_to_manifold_attractor(
        self,
        q_pred: torch.Tensor,
        q_curr: torch.Tensor,
        q_prev: Optional[torch.Tensor] = None,
        active_stream_ref: Optional[Tuple[str, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[str, int]]]:
        """
        流形吸引子本征态正交吸附（零魔数、纯内积共振 + 法向词法汇点正交透明滤除 + OverlayFS 层级遮蔽）。
        """
        q_c = F.normalize(q_curr.detach().float().view(1, D_BKP), dim=-1)
        q_p = F.normalize(q_prev.detach().float().view(1, D_BKP), dim=-1) if q_prev is not None else q_c
        # 1-Jet 入射切向量：前驱轨迹积分态 q_p 在当前切空间 T_{q_c}S^{2047} 上的正交投影（⟨dq, q_c⟩ ≡ 0）。
        # 注意：写成 q_c - ⟨q_c,q_p⟩·q_c 时 dq 恒平行于 q_c，单位化后 dq_unit ≡ q_c，ψ 退化为纯 0-Jet
        # 位置向量 —— 「同尾不同前缀」两条轨迹的 ψ 内积恒为 1.0（同后缀问句塌缩、双锥判据全部失效）。
        dq = q_p - (q_c * q_p).sum(dim=-1, keepdim=True) * q_c
        dq_norm = dq.norm(dim=-1, keepdim=True)
        has_tan = (dq_norm > 1e-5).float()
        dq_unit = F.normalize(dq, dim=-1)
        # `洞见2.md` 定理三：句首零初速鞍点简并的宏观潮汐切场破缺（Stark Effect）。
        # 当局部切向推进严格消失（has_tan == 0，句首 / 相变正交重置后的零初速鞍点）时，1-Jet 切纤维方向
        # 在几何上完全未定义，此时由当前会话 `Context.pmc` (COW_PRIVATE 包) 的宏观势场质心 q̄_ctx
        # 在 T_{q_c}S^{2047} 上正交投射出单位潮汐切向量 xi_hat = Normalize(q̄_ctx - <q̄_ctx, q_c> q_c)，
        # 纯几何打破零初速简并（零符号表、零词性规则）。若会话为空、或该投影淹没在母体超球面热噪底
        # (AMBIENT_NOISE_FLOOR = 1/sqrt(D)) 以下，则保持原 q_c 纯 0-Jet 态不动。
        if float(has_tan.item()) < 0.5:
            tidal = self._context_tidal_tangent(q_c)
            if tidal is not None:
                dq_unit = tidal
                has_tan = torch.ones_like(has_tan)
        psi = F.normalize(
            JET_NORMAL_ALPHA_STAR * q_c
            + has_tan * JET_TANGENT_NORM_STAR * dq_unit
            + (1.0 - has_tan) * (1.0 - JET_NORMAL_ALPHA_STAR) * q_c,
            dim=-1,
        )

        q1_psi, q2_psi = self.pmc_manager._standardize_subqueries(psi, update_center=False)
        q_sphere_psi = F.normalize(torch.stack([q1_psi, q2_psi], dim=2).reshape(1, D_BKP).float(), dim=-1)

        # 判决域严格统一在全空间 1-Jet 内积（⟨ψ, u_m⟩ = ½ + ½·cos(Δθ_tan)，α* = β* = 1/√2），与训练端
        # `geodesic_kaczmarz_snap_update::key_fork_aperture` 严格同源：
        # 精确命中孔径 = α*² + β*²·cos(π/4) = (1 + 1/√2)/2 ≈ 0.85355 ⇔ 切向入射夹角 Δθ_tan ≤ π/4（正交 Voronoi 等分面）。
        # （旧实现把三维 60° 刚球接吻的 cos(π/6)=√3/2 搬进 2048 维超球面并凑出 (4+√3)/6≈0.9553，与 u_i ⟂ u_j 正交公理错位。）
        key_tangent_aperture = JET_NORMAL_ALPHA_STAR ** 2 + JET_TANGENT_NORM_STAR ** 2 * SIMPLEX_2_GEODESIC_PROJ
        # 同基底（同一字符位置）锁定孔径取正交 Voronoi 等分面 cos(π/4) = 1/√2 ≈ 0.7071：
        # ⟨ψ, u_m⟩ ≥ 1/√2 ⇔ u_m 与 1-Jet 入射态夹角 ≤ 45°，即「该字在流形上确有定义，只是语境为新组合」。
        # 跨字符时 ⟨ψ, u_m⟩ = ½⟨q_c, u⟩ + ½⟨d̂q, u⟩ 的极值上确界仅约 0.55（母体热噪底 1/√D × 冈贝尔极值 ≈ 0.07），
        # 远低于 1/√2，故绝不会跨字乱跳（句末 `。` 时该支路自然落空 → terminal_sink_attractor 自然停机）。
        base_position_aperture = SIMPLEX_2_GEODESIC_PROJ
        q_pred_unit = F.normalize(q_pred.detach().float().view(1, D_BKP), dim=-1)
        best_rank = -1e9
        best_target: Optional[torch.Tensor] = None
        best_ref: Optional[Tuple[str, int]] = None
        best_base_rank = -1e9
        best_base_target: Optional[torch.Tensor] = None
        best_base_ref: Optional[Tuple[str, int]] = None

        for pid in reversed(self.pmc_manager.l1_active_pkg_ids):
            mk = self.pmc_manager._mod_key(pid)
            if mk not in self.pmc_manager.packages:
                continue
            pkg = self.pmc_manager.packages[mk]
            if not isinstance(pkg, PMCPackage):
                continue
            act_mask = pkg.scales[:, 1] > 1e-6
            if not bool(act_mask.any()):
                continue
            act_eids = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
            u_act, v_act = pkg.dequantize_expert_uv(act_eids)
            u_unit = F.normalize(u_act.float(), dim=-1)
            v_f = v_act.float()
            v_perp_all = v_f - (v_f * q_c).sum(dim=-1, keepdim=True) * q_c
            v_perp_norms = v_perp_all.norm(dim=-1)
            has_tangent_flow = v_perp_norms > (v_f.norm(dim=-1) * SIMPLEX_3_BARYCENTER_PROJ)
            if not bool(has_tangent_flow.any()):
                continue
            w_unit = F.normalize(v_perp_all, dim=-1)
            sims = torch.matmul(q_sphere_psi, u_unit.t()).squeeze(0)
            sims = sims.masked_fill(~has_tangent_flow, -1.0)
            # `洞见2.md` 定理二：MPU ⊕ PMC 双端边值共振（过去锥 ∂_- 与未来锥 ∂_+ 的边值问题）。
            #   入射端 s_in  = ⟨ψ(τ), u_m⟩          —— 微专家能指 Key 与已走过的因果史相干（训练端同一判决域）
            #   出射端 s_out = ⟨q_pred(τ+1), ŵ_m⟩   —— MPU 12 层平行移动预测场与微专家所指 Value 推前方向相干
            # α* = β* = 1/√2 等权 ⇒ 边值共振总分 S = (s_in + s_out)/√2，排序与 s_in + s_out 严格同序。
            # 铁律：孔径门限只作用在入射端 s_in 上（保证「训练如何分列 ⇒ 推理如何命列」自同构不被破坏）；
            # 出射端仅用于在已通过孔径的候选之间做流场一致性排序，绝不因 q_pred 噪声放过孔径外的候选
            # （否则离流形预测会经逆阿达玛变换解出 `蚄` / `绀么` 一类型混频幻觉字）。
            rank = sims + torch.matmul(q_pred_unit, w_unit.t()).squeeze(0)
            exact_ok = sims >= key_tangent_aperture
            if bool(exact_ok.any()):
                sc = rank.masked_fill(~exact_ok, -1e9)
                pos = int(sc.argmax().item())
                if float(rank[pos].item()) > best_rank:
                    best_rank = float(rank[pos].item())
                    best_target = F.normalize(v_perp_all[pos].unsqueeze(0), dim=-1)
                    best_ref = (pkg.pkg_id, int(act_eids[pos].item()))
            base_ok = sims >= base_position_aperture
            if bool(base_ok.any()):
                sc2 = rank.masked_fill(~base_ok, -1e9)
                pos2 = int(sc2.argmax().item())
                if float(rank[pos2].item()) > best_base_rank:
                    best_base_rank = float(rank[pos2].item())
                    best_base_target = F.normalize(v_perp_all[pos2].unsqueeze(0), dim=-1)
                    best_base_ref = (pkg.pkg_id, int(act_eids[pos2].item()))
            if bool(exact_ok.any()) and pkg.mount_mode == PMCMountMode.COW_PRIVATE:
                break

        if best_target is not None:
            return best_target.squeeze(0).to(q_pred.dtype), best_ref
        if best_base_target is not None:
            return best_base_target.squeeze(0).to(q_pred.dtype), best_base_ref
        # 全流形都不存在 ⟨ψ, u_m⟩ ≥ cos(π/4) 的同基底吸引子 ⇒ 当前状态位于流形外静止汇点（句末 `。` 等）。
        # 返回当前基底 q_c 自身（cos_stay ≡ 1.0），令外层循环精确落入 `vacuum_fixed_point` /
        # `terminal_sink_attractor` 自然停机；绝不回退解码离流形 q_pred（那会经逆阿达玛变换解出 `蚄`/`绀么` 幻觉字）。
        return q_c.squeeze(0).to(q_pred.dtype), None

    @torch.no_grad()
    def _context_tidal_tangent(self, q_c: torch.Tensor) -> Optional[torch.Tensor]:
        """
        `洞见2.md` 定理三：`Context.pmc` 宏观潮汐切场（Stark Effect）闭式构造。

        在零初速鞍点（局部 dq ≡ 0）上，1-Jet 切纤维方向在几何上无定义。此时取当前会话写时复制包
        (COW_PRIVATE = `Context.pmc`) 内全部活跃微专家 Value 层 v_m 的宏观势场质心
            q̄_ctx = Normalize( mean_m v_m )
        并在当前基点切空间正交投射出潮汐切向量：
            xi_hat = Normalize( q̄_ctx - <q̄_ctx, q_c> q_c )
        纯几何打破简并，零符号表 / 零词性规则。若投影模长不超过母体超球面热噪底 1/sqrt(D)，返回 None。
        """
        for pid in reversed(self.pmc_manager.l1_active_pkg_ids):
            mk = self.pmc_manager._mod_key(pid)
            if mk not in self.pmc_manager.packages:
                continue
            pkg = self.pmc_manager.packages[mk]
            if not isinstance(pkg, PMCPackage) or pkg.mount_mode != PMCMountMode.COW_PRIVATE:
                continue
            act_eids = torch.nonzero(pkg.scales[:, 1] > 1e-6, as_tuple=False).squeeze(-1)
            if act_eids.numel() == 0:
                continue
            _, v_act = pkg.dequantize_expert_uv(act_eids)
            q_ctx_bar = F.normalize(v_act.float().mean(dim=0, keepdim=True), dim=-1)
            xi = q_ctx_bar - (q_ctx_bar * q_c).sum(dim=-1, keepdim=True) * q_c
            if float(xi.norm().item()) <= AMBIENT_NOISE_FLOOR:
                continue
            return F.normalize(xi, dim=-1)
        return None

    def train_manifold_trajectory(
        self,
        raw_text_or_wavepackets: Union[str, torch.Tensor],
        snap_rate: float = 1.0,
        enable_auto_mitosis: bool = True,
        mpu_optimizer: Optional[torch.optim.Optimizer] = None,
        domain_hint: str = "general",
        auto_evolve: bool = True,
        eval_before_after: bool = False,
    ) -> Dict[str, Any]:
        """
        统一流形轨迹训练引擎（Unified Manifold Trajectory Training — 分支 C 球面并行训练 + Kaczmarz 一步更新）：
        - 默认 `eval_before_after=False`：关闭 `out_before` 和 `out_after` 的额外两次 `mpu(...)` 前向推理，
          单步仅执行 1 次 `mpu(...)` 前向，直接用 `out_train.loss` 作为当前步监控指标；
        - 当 `eval_before_after=True` 时，额外测量单步更新前后的 `loss_before -> loss_after` 弦长误差对比。
        """
        if isinstance(raw_text_or_wavepackets, str):
            q_seq, surface_chunks = self.transducer.segment_text_to_wavepackets(
                raw_text_or_wavepackets, pmc_manager=self.pmc_manager
            )
        else:
            q_seq = F.normalize(raw_text_or_wavepackets.to(self.device).float().reshape(-1, D_BKP), dim=-1)
            surface_chunks = []

        if q_seq.size(0) < 2:
            return {
                "step": int(self.manifold_step),
                "num_wavepackets": int(q_seq.size(0)),
                "surface_chunks": surface_chunks,
                "loss": 0.0,
                "loss_before": 0.0,
                "loss_after": 0.0,
                "kaczmarz_stats": {},
                "forest_events": [],
            }

        self.manifold_step += 1
        q_waist_seq = self.compute_trajectory_waist_states(q_seq)
        q_curr = q_seq[:-1].unsqueeze(0)  # (1, T-1, 2048)
        q_target = q_seq[1:].unsqueeze(0)  # (1, T-1, 2048)
        if q_seq.size(0) > 2:
            q_prev = torch.cat([q_curr[:, :1, :], q_waist_seq[:-2].unsqueeze(0)], dim=1)
        else:
            q_prev = q_curr[:, :1, :]

        loss_before = 0.0
        if eval_before_after:
            with torch.no_grad():
                out_before = self.mpu(q_curr, q_prev=q_prev, pmc_manager=self.pmc_manager, q_target=q_target)
                loss_before = float(out_before.loss.detach().cpu()) if out_before.loss is not None else 1.0

        # 1. PMC 无 AdamW 闭式 Kaczmarz + 罗德里格斯大圆旋转一步批处理锁死
        self.pmc_manager.train(True)
        kaczmarz_stats = self.pmc_manager.geodesic_kaczmarz_snap_update(
            q_curr=q_curr,
            q_prev=q_prev,
            q_target=q_target,
            snap_rate=snap_rate,
            enable_auto_mitosis=enable_auto_mitosis,
        )
        # 流线偶极坍缩成词 (Streamline Dipole Nucleation): 直接从 2048 维张量波包逆变换解码成核，零外部字符串列表依赖
        n_seq = int(q_seq.size(0))
        nucleated_count = 0
        last_paired_idx = -2
        for d_idx in kaczmarz_stats.get("locked_dipole_indices", []):
            if d_idx <= last_paired_idx + 1:
                continue
            if d_idx + 1 < n_seq:
                w1 = self.transducer.decode_wavepacket_to_string(q_seq[d_idx])
                w2 = self.transducer.decode_wavepacket_to_string(q_seq[d_idx + 1])
                if (
                    len(w1) == 1
                    and len(w2) == 1
                    and self.transducer.classify_char_phase(w1[0]) == UnicodePhaseClass.CJK_IDEOGRAPH
                    and self.transducer.classify_char_phase(w2[0]) == UnicodePhaseClass.CJK_IDEOGRAPH
                ):
                    next_w = (
                        self.transducer.decode_wavepacket_to_string(q_seq[d_idx + 2])
                        if (d_idx + 2 < n_seq)
                        else None
                    )
                    res_eid = self.nucleate_composite_word_sink(
                        w1 + w2, next_w, head_word_str=w1, tail_word_str=w2
                    )
                    if res_eid >= 0:
                        last_paired_idx = d_idx
                        nucleated_count += 1

        # 2. 若处于 MPU 联合训练阶段（分支 C 并行训练），单步仅执行 1 次 mpu(...) 前向与反向传播
        train_loss: Optional[float] = None
        if mpu_optimizer is not None:
            self.mpu.train()
            mpu_optimizer.zero_grad(set_to_none=True)
            out_train = self.mpu(q_curr, q_prev=q_prev, pmc_manager=self.pmc_manager, q_target=q_target)
            assert out_train.loss is not None
            out_train.loss.backward()
            mpu_optimizer.step()
            # 若使用 Agile 降维配置 (d_model < 2048)，自动执行 Stiefel 正交流形重投影；原生 2048 维下为空操作
            self.mpu.project_stiefel_frames()
            for layer in self.mpu.module2_lower_stack:
                layer.moe.update_expert_bias()
            for layer in self.mpu.module4_upper_stack:
                layer.moe.update_expert_bias()
            train_loss = float(out_train.loss.detach().cpu())

        if eval_before_after:
            with torch.no_grad():
                self.mpu.eval()
                self.pmc_manager.train(True)
                out_after = self.mpu(q_curr, q_prev=q_prev, pmc_manager=self.pmc_manager, q_target=q_target)
                loss_after = float(out_after.loss.detach().cpu()) if out_after.loss is not None else 0.0
        else:
            if train_loss is None:
                with torch.no_grad():
                    self.mpu.eval()
                    self.pmc_manager.train(True)
                    out_single = self.mpu(q_curr, q_prev=q_prev, pmc_manager=self.pmc_manager, q_target=q_target)
                    train_loss = float(out_single.loss.detach().cpu()) if out_single.loss is not None else 0.0
            loss_before = train_loss
            loss_after = train_loss

        # 3. 按时间步或满载信号自动触发 PMCManager 内聚的六大森林自治演化算子
        forest_events: List[Dict[str, Any]] = []
        pkg_w = self.pmc_manager.get_writable_package()
        needs_urgent_expand = bool(pkg_w is not None and getattr(pkg_w, "_needs_quadrant_expand", False))
        if auto_evolve and (self.manifold_step % self.auto_evolve_interval == 0 or needs_urgent_expand):
            forest_events = self.pmc_manager.step_autonomous_forest_evolution(
                step=self.manifold_step,
                q_probe=q_curr,
                domain_hint=domain_hint,
            )

        curr_loss = train_loss if train_loss is not None else loss_after
        return {
            "step": int(self.manifold_step),
            "num_wavepackets": int(q_seq.size(0)),
            "surface_chunks": surface_chunks,
            "loss": round(curr_loss, 6),
            "loss_before": round(loss_before, 6),
            "loss_after": round(loss_after, 6),
            "kaczmarz_stats": kaczmarz_stats,
            "forest_events": forest_events,
        }

    def drag_and_drop_ingest(
        self,
        raw_text: str,
        snap_rate: float = 1.0,
        enable_auto_mitosis: bool = True,
        mpu_optimizer: Optional[torch.optim.Optimizer] = None,
        domain_hint: str = "general",
        auto_evolve: bool = True,
        eval_before_after: bool = False,
    ) -> Dict[str, Any]:
        return self.train_manifold_trajectory(
            raw_text_or_wavepackets=raw_text,
            snap_rate=snap_rate,
            enable_auto_mitosis=enable_auto_mitosis,
            mpu_optimizer=mpu_optimizer,
            domain_hint=domain_hint,
            auto_evolve=auto_evolve,
            eval_before_after=eval_before_after,
        )

    @torch.no_grad()
    def erase_manifold_trajectory(
        self,
        raw_text_or_wavepackets: Union[str, torch.Tensor],
        erase_rate: float = 1.0,
        eval_before_after: bool = False,
    ) -> Dict[str, Any]:
        """
        逆向流形轨迹擦除引擎（Inverse Manifold Trajectory Unlearning）：
        与 `train_manifold_trajectory` 严格对偶的闭式机器遗忘接口，支持：
        - 独占概念微专家触发公理 9「细胞凋亡（Cellular Apoptosis）」原位清零；
        - 共享语法主干微专家执行秩-1 平行推力正交剥离与逆罗德里格斯回退；
        - 流线邻接表 `stream_next_ptr` 拓扑断链。
        """
        if isinstance(raw_text_or_wavepackets, str):
            q_seq, surface_chunks = self.transducer.segment_text_to_wavepackets(
                raw_text_or_wavepackets, pmc_manager=self.pmc_manager
            )
        else:
            q_seq = F.normalize(raw_text_or_wavepackets.to(self.device).float().reshape(-1, D_BKP), dim=-1)
            surface_chunks = []

        if q_seq.size(0) < 2:
            return {
                "num_wavepackets": int(q_seq.size(0)),
                "surface_chunks": surface_chunks,
                "loss_before": 0.0,
                "loss_after": 0.0,
                "erase_stats": {},
            }

        self.mpu.eval()
        q_waist_seq = self.compute_trajectory_waist_states(q_seq)
        q_curr = q_seq[:-1].unsqueeze(0)
        q_target = q_seq[1:].unsqueeze(0)
        if q_seq.size(0) > 2:
            q_prev = torch.cat([q_curr[:, :1, :], q_waist_seq[:-2].unsqueeze(0)], dim=1)
        else:
            q_prev = q_curr[:, :1, :]

        loss_before = 0.0
        if eval_before_after:
            out_before = self.mpu(q_curr, q_prev=q_prev, pmc_manager=self.pmc_manager, q_target=q_target)
            loss_before = float(out_before.loss.detach().cpu()) if out_before.loss is not None else 0.0

        erase_stats = self.pmc_manager.geodesic_kaczmarz_erase_downdate(
            q_curr=q_curr,
            q_prev=q_prev,
            q_target=q_target,
            erase_rate=erase_rate,
        )

        loss_after = loss_before
        if eval_before_after:
            out_after = self.mpu(q_curr, q_prev=q_prev, pmc_manager=self.pmc_manager, q_target=q_target)
            loss_after = float(out_after.loss.detach().cpu()) if out_after.loss is not None else 0.0

        return {
            "num_wavepackets": int(q_seq.size(0)),
            "surface_chunks": surface_chunks,
            "loss_before": round(loss_before, 6),
            "loss_after": round(loss_after, 6),
            "erase_stats": erase_stats,
        }

    @torch.no_grad()
    def drag_and_drop_erase(
        self,
        raw_text: str,
        erase_rate: float = 1.0,
        eval_before_after: bool = False,
    ) -> Dict[str, Any]:
        return self.erase_manifold_trajectory(
            raw_text_or_wavepackets=raw_text,
            erase_rate=erase_rate,
            eval_before_after=eval_before_after,
        )

    @torch.no_grad()
    def run_autonomous_topology_cycle(
        self,
        q_probe: Optional[torch.Tensor] = None,
        domain_hint: str = "general",
    ) -> Dict[str, Any]:
        """
        显式触发一次 `PMCManager` 的六大森林自治算子巡检并返回森林全局快照：
        - Auto-Split   : 二分图拉普拉斯谱双聚类裂变 + BridgeAB
        - Auto-Expand  : 四象限 (a+b)^2 零误差倍增扩容
        - Auto-Merge   : 跨包三元正交聚变 (A ∩ B) ⊕ (A \\ B) ⊕ (B \\ A)
        - Auto-Spawn   : 冈贝尔极值尾概率未知流形新包孵化
        - Auto-Closure : 双正交笛卡尔闭包成核
        - Auto-Mitosis : 切向复共轭有丝分裂
        """
        events = self.pmc_manager.step_autonomous_forest_evolution(
            step=self.manifold_step,
            q_probe=q_probe,
            domain_hint=domain_hint,
        )
        snap = self.pmc_manager.snapshot_forest_state(step=self.manifold_step)
        pkg = self.pmc_manager.get_writable_package()
        active_pages = int((pkg.scales[:, 1] > 1e-6).sum().item()) if pkg is not None else 0
        grid_k = int(pkg.grid_k) if pkg is not None else 0
        occupancy = active_pages / float(max(1, pkg.num_experts)) if pkg is not None else 0.0
        return {
            "step": int(self.manifold_step),
            "pkg_id": pkg.pkg_id if pkg is not None else "",
            "grid_k": grid_k,
            "active_pages": active_pages,
            "occupancy_ratio": round(occupancy, 4),
            "auto_expanded": any(e.get("op") == "Auto-Expand" for e in events),
            "total_kaczmarz_snaps": int(self.pmc_manager.total_kaczmarz_snaps),
            "total_mitosis_spawns": int(self.pmc_manager.total_mitosis_spawns),
            "events": events,
            "forest_snapshot": snap,
        }

    @torch.no_grad()
    def mount_context_pmc(
        self,
        session_id: str = "Context_Session.pmc",
        grid_k: int = 64,
    ) -> PMCPackage:
        """
        OverlayFS 会话增量流形挂载（Context-as-a-Manifold）：
        - 将所有已挂载主干包锁定为只读 `PMCMountMode.RO_SYS`（100% 物理防污染与防越狱篡改）；
        - 挂载当前对话窗口私有的可写增量流形包 `Context.pmc` (`PMCMountMode.COW_PRIVATE`)；
        - 走过的上下文轨迹实时在 `Context.pmc` 中凝结为局部势场，与主干流形叠加成 V_base (+) V_ctx，
          无需任何指数移动平均（EMA）衰减率，即可实现跨任意句距的 0 衰减精确召回！
        """
        if not hasattr(self, "_saved_base_mount_modes"):
            self._saved_base_mount_modes: Dict[str, PMCMountMode] = {}
        for pkg in self.pmc_manager.mounted_packages:
            if pkg.pkg_id != session_id and pkg.mount_mode != PMCMountMode.COW_PRIVATE:
                self._saved_base_mount_modes[pkg.pkg_id] = pkg.mount_mode
                pkg.mount_mode = PMCMountMode.RO_SYS

        mk = self.pmc_manager._mod_key(session_id)
        if mk in self.pmc_manager.packages:
            ctx_pkg = self.pmc_manager.packages[mk]
            ctx_pkg.mount_mode = PMCMountMode.COW_PRIVATE
            if session_id not in self.pmc_manager.l1_active_pkg_ids:
                self.pmc_manager.l1_active_pkg_ids.append(session_id)
            return ctx_pkg  # type: ignore[return-value]

        ctx_pkg = PMCPackage(
            pkg_id=session_id,
            grid_k=grid_k,
            mount_mode=PMCMountMode.COW_PRIVATE,
            is_base_pkg=False,
            device=self.device,
        )
        self.pmc_manager.mount_package(ctx_pkg, pin_to_l1=True)
        self._active_context_pkg_id = session_id
        return ctx_pkg

    @torch.no_grad()
    def unmount_context_pmc(
        self,
        session_id: Optional[str] = None,
        commit_to_base: bool = False,
    ) -> Dict[str, Any]:
        """
        卸载当前对话窗口的 `Context.pmc`：
        - 若 `commit_to_base=False`（默认）：直接丢弃临时会话增量，恢复主干包原有挂载状态，主干流形 100% 零污染；
        - 若 `commit_to_base=True`：调用 `PMCPackage.bkp_merge_triadic_bundle` 将 `Context.pmc` 无损缝合进主干流形，实现按需持续学习。
        """
        sid = session_id or getattr(self, "_active_context_pkg_id", "Context_Session.pmc")
        saved_modes = getattr(self, "_saved_base_mount_modes", {})
        for pkg in self.pmc_manager.mounted_packages:
            if pkg.pkg_id in saved_modes:
                pkg.mount_mode = saved_modes[pkg.pkg_id]
        saved_modes.clear()

        mk = self.pmc_manager._mod_key(sid)
        merged_pages = 0
        if mk in self.pmc_manager.packages:
            ctx_pkg = self.pmc_manager.packages[mk]
            if commit_to_base and isinstance(ctx_pkg, PMCPackage):
                base_pkg: Optional[PMCPackage] = None
                for pkg in self.pmc_manager.mounted_packages:
                    if pkg.pkg_id != sid and isinstance(pkg, PMCPackage) and not pkg.is_bridge_pkg:
                        base_pkg = pkg
                        break
                if base_pkg is not None:
                    merged_pkg = PMCPackage.bkp_merge_triadic_bundle(
                        base_pkg, ctx_pkg, merged_id=base_pkg.pkg_id
                    )
                    merged_pkg.mount_mode = base_pkg.mount_mode
                    merged_pkg.is_base_pkg = base_pkg.is_base_pkg
                    self.pmc_manager.mount_package(merged_pkg, pin_to_l1=True)
                    merged_pages = int((merged_pkg.scales[:, 1] > 1e-6).sum().item())
            self.pmc_manager.unmount_package(sid)

        self._active_context_pkg_id = None
        return {
            "unmounted_session": sid,
            "committed_to_base": bool(commit_to_base),
            "merged_active_pages": merged_pages,
        }

    @torch.no_grad()
    def generate_text(
        self,
        user_prompt: str,
        max_steps: int = 24,
        use_context_pmc: bool = True,
        ingest_prompt_into_context: bool = True,
    ) -> Dict[str, Any]:
        """
        零特殊 Token（无需 `<|user|>` / `<|assistant|>`）的第一性原理对话生成引擎：
        1. 阶段一（User Secant Impulse，外部割线冲量注入）：
           用户的输入作为外部割线轨迹一次性注入系统，若 `use_context_pmc=True` 则实时压印进当前会话的 `Context.pmc`，
           并将状态推至句末高势能释放点 `q(tau_0)` 及入射初速度方向；
        2. 阶段二（Surface Geodesic Rollout，流形表面测地滑行）：
           外部冲量撤除后，状态在叠加流形 `M_base (+) M_ctx` 表面切向量场与 `stream_next_ptr` 驱动下自主滑行，
           经三态总线 `Branch B` + 流形吸引子本征态吸附 + UTF-8 子空间正交解码逐拍吐出自然语言符号，
           直至落入负散度静止吸引子（切向推力消失或抵达句末不动点）自然停机！
        """
        if use_context_pmc and getattr(self, "_active_context_pkg_id", None) is None:
            self.mount_context_pmc()

        q_seq, prompt_chunks = self.transducer.segment_text_to_wavepackets(
            user_prompt, pmc_manager=self.pmc_manager
        )
        if q_seq.size(0) == 0:
            return {
                "prompt": user_prompt,
                "prompt_chunks": [],
                "generated_chunks": [],
                "generated_text": "",
                "steps": 0,
                "stop_reason": "empty_prompt",
            }

        prompt_arc_reset = self.compute_sentence_arc_reset_mask(prompt_chunks, int(q_seq.size(0)))
        if use_context_pmc and ingest_prompt_into_context and q_seq.size(0) >= 2:
            q_waist_ing = self.compute_trajectory_waist_states(q_seq, arc_reset_mask=prompt_arc_reset)
            q_c_ing = q_seq[:-1].unsqueeze(0)
            q_t_ing = q_seq[1:].unsqueeze(0)
            if q_seq.size(0) > 2:
                q_p_ing = torch.cat([q_c_ing[:, :1, :], q_waist_ing[:-2].unsqueeze(0)], dim=1)
            else:
                q_p_ing = q_c_ing[:, :1, :]
            self.pmc_manager.geodesic_kaczmarz_snap_update(
                q_curr=q_c_ing,
                q_prev=q_p_ing,
                q_target=q_t_ing,
                snap_rate=1.0,
                enable_auto_mitosis=True,
            )

        q_traj = q_seq.clone()
        active_stream_ref: Optional[Tuple[str, int]] = None
        if q_seq.size(0) >= 2:
            q_waist_prompt = self.compute_trajectory_waist_states(q_seq, arc_reset_mask=prompt_arc_reset)
            for p_idx in range(q_seq.size(0) - 1):
                qp_step = q_waist_prompt[p_idx - 1] if p_idx >= 1 else q_seq[0]
                _, active_stream_ref = self.snap_to_manifold_attractor(
                    q_pred=q_seq[p_idx + 1],
                    q_curr=q_seq[p_idx],
                    q_prev=qp_step,
                    active_stream_ref=active_stream_ref,
                )

        generated_chunks: List[str] = []
        step_traces: List[Dict[str, Any]] = []
        stop_reason = "max_steps_reached"
        terminal_punct = {"。", "！", "？", ".", "!", "?", "\n"}

        for step_idx in range(max_steps):
            q_curr = q_traj[-1:].unsqueeze(0)
            if q_traj.size(0) >= 2:
                q_waist_hist = self.compute_trajectory_waist_states(q_traj[:-1])
                q_prev = q_waist_hist[-1:].unsqueeze(0)
            else:
                q_prev = q_curr.clone()

            bus_out = self.step_tri_state_bus(
                q_curr=q_curr,
                q_prev=q_prev,
                max_internal_curl_ticks=2,
            )
            q_raw_next = bus_out["q_final"]
            q_snapped, snapped_ref = self.snap_to_manifold_attractor(
                q_pred=q_raw_next,
                q_curr=q_curr[:, -1, :],
                q_prev=q_prev[:, -1, :],
                active_stream_ref=active_stream_ref,
            )
            active_stream_ref = snapped_ref

            cos_stay = float(F.cosine_similarity(q_snapped.view(1, -1), q_curr.view(1, -1)).item())
            if cos_stay > 0.995 and snapped_ref is None:
                stop_reason = "vacuum_fixed_point"
                break

            emitted_chunk = self.transducer.decode_wavepacket_to_string(q_snapped)
            if len(emitted_chunk) == 0:
                stop_reason = "empty_wavepacket_sink"
                break

            if len(generated_chunks) >= 1 and emitted_chunk == generated_chunks[-1]:
                stop_reason = "attractor_fixed_point"
                break

            generated_chunks.append(emitted_chunk)
            step_traces.append(
                {
                    "step": step_idx + 1,
                    "chunk": emitted_chunk,
                    "snapped_expert": f"{snapped_ref[0]}#{snapped_ref[1]}" if snapped_ref else "mpu_free",
                    "div_v": round(bus_out["div_trace"][-1], 4) if bus_out["div_trace"] else 0.0,
                }
            )

            q_traj = torch.cat([q_traj, q_snapped.view(1, D_BKP)], dim=0)

            if any(emitted_chunk.endswith(p) for p in terminal_punct):
                q_waist_end = self.compute_trajectory_waist_states(q_traj[:-1])
                _, next_ref = self.snap_to_manifold_attractor(
                    q_pred=q_traj[-1],
                    q_curr=q_traj[-1],
                    q_prev=q_waist_end[-1],
                )
                if next_ref is None:
                    stop_reason = "terminal_sink_attractor"
                    break

        return {
            "prompt": user_prompt,
            "prompt_chunks": prompt_chunks,
            "generated_chunks": generated_chunks,
            "generated_text": "".join(generated_chunks),
            "steps": len(generated_chunks),
            "stop_reason": stop_reason,
            "trace": step_traces,
        }

    @torch.no_grad()
    def decompile_pmc_to_cfg(
        self,
        pkg: Optional[PMCPackage] = None,
        max_nodes: int = 32,
    ) -> Dict[str, Any]:
        """
        神经-符号二象性反编译器（Neuro-Symbolic Manifold Decompiler）：
        利用全息换能器 H_2048^{-1} 的 100% 确定性可逆特性，直接把 `.pmc` 中的微专家神经元 `(u_m, v_m)`
        和硬件流线指针表 `stream_next_ptr[m]` 反编译为人类可读的符号控制流图（Symbolic Control Flow Graph, CFG）！
        """
        target_pkg = pkg or self.pmc_manager.get_writable_package()
        if target_pkg is None and len(self.pmc_manager.mounted_packages) > 0:
            first_pkg = self.pmc_manager.mounted_packages[0]
            if isinstance(first_pkg, PMCPackage):
                target_pkg = first_pkg
        if target_pkg is None:
            return {"pkg_id": "", "num_active_experts": 0, "cfg_nodes": [], "pseudocode": ""}

        act_mask = target_pkg.scales[:, 1] > 1e-6
        act_eids = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
        if act_eids.numel() == 0:
            return {"pkg_id": target_pkg.pkg_id, "num_active_experts": 0, "cfg_nodes": [], "pseudocode": ""}

        counts = target_pkg.activation_counts[act_eids].float()
        order = torch.argsort(counts, descending=True)[: min(max_nodes, int(act_eids.numel()))]
        sel_eids = act_eids[order]
        u_mat, v_mat = target_pkg.dequantize_expert_uv(sel_eids)

        cfg_nodes: List[Dict[str, Any]] = []
        pseudo_lines: List[str] = []

        for idx in range(int(sel_eids.numel())):
            eid = int(sel_eids[idx].item())
            r_idx = eid // target_pkg.grid_k
            c_idx = eid % target_pkg.grid_k
            u_vec = F.normalize(u_mat[idx].float(), dim=-1)
            v_vec = v_mat[idx].float()
            trigger_sym = self.transducer.decode_wavepacket_to_string(u_vec)
            q_c_clean = (
                self.transducer.encode_string_to_wavepacket(trigger_sym)
                if len(trigger_sym) > 0
                else u_vec
            )
            v_perp = v_vec - (v_vec * q_c_clean).sum(dim=-1, keepdim=True) * q_c_clean
            q_next_state = F.normalize(v_perp, dim=-1) if float(v_perp.norm().item()) > 1e-5 else q_c_clean

            emit_sym = self.transducer.decode_wavepacket_to_string(q_next_state)
            ptrs = [int(p.item()) for p in target_pkg.stream_next_ptr[eid] if int(p.item()) >= 0]
            div_local = float((u_vec * F.normalize(v_vec, dim=-1)).sum().item())
            hits = float(target_pkg.activation_counts[eid].item())

            node_info = {
                "eid": eid,
                "grid_coord": f"({r_idx}, {c_idx})",
                "hits": int(hits),
                "trigger_symbol": trigger_sym,
                "emit_symbol": emit_sym,
                "div_signature": round(div_local, 4),
                "goto_eids": ptrs,
            }
            cfg_nodes.append(node_info)
            goto_str = ", ".join(f"EID_{p}" for p in ptrs) if ptrs else "RETURN_SINK"
            pseudo_lines.append(
                f"[EID_{eid} @ {node_info['grid_coord']} | hits={int(hits)}] "
                f"IF state ≈ {repr(trigger_sym)} THEN EMIT {repr(emit_sym)} -> GOTO ({goto_str})"
            )

        return {
            "pkg_id": target_pkg.pkg_id,
            "num_active_experts": int(act_eids.numel()),
            "cfg_nodes": cfg_nodes,
            "pseudocode": "\n".join(pseudo_lines),
        }


