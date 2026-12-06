#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2.2.2 结构整理代码发生器（一次性脚本）：
  A. penrose_v2/wavepacket_mpu.py  ->  layer / trainer / algebra / facade
  B. test_remote.py                ->  tests/common + tests/stage1..6 + 薄 CLI
全部按 ast 已核实的行区间逐行搬运，禁止重打，保证数学语义逐 bit 不变。
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_lines(rel: str):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as handle:
        return handle.read().splitlines()


def seg(lines, a: int, b: int) -> str:
    """1-based 闭区间切片，去掉首尾多余空行后返回（LF 连接）。"""
    chunk = list(lines[a - 1 : b])
    while chunk and not chunk[0].strip():
        chunk.pop(0)
    while chunk and not chunk[-1].strip():
        chunk.pop()
    return "\n".join(chunk)


def write(rel: str, text: str) -> None:
    path = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not text.endswith("\n"):
        text += "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(f"[WRITE] {rel}  ({text.count(chr(10))} lines, {len(text.encode('utf-8'))} B)")


# ============================================================================ #
# A. wavepacket_mpu.py 拆分
# ============================================================================ #
WP = read_lines("penrose_v2/wavepacket_mpu.py")
assert "TWO_PI_OVER_MOD = 2.0 * math.pi / 256.0" in WP[34], WP[34]
assert WP[45].startswith("def canonicalize_unique_samples"), WP[45]
assert WP[97].startswith("class TorusWavepacketLayer"), WP[97]
assert WP[521].strip() == "}", WP[521]
assert WP[522].startswith("class DiffusionWavepacketTrainer"), WP[522]
assert WP[1771].strip() == "}", WP[1771]
assert WP[1774].strip().startswith("# ===="), WP[1774]
assert WP[1780].startswith("def _blank_layer_like"), WP[1780]
assert "unlearn_wavepacket_samples" in WP[2091], WP[2091]

LAYER_HDR = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2 支柱 5 —— 环面相干波包层（Wavepacket Layer）
=========================================================
唯一统一基元（零缝合，全宇宙只有这一种原子）：

    ψ_m(h) = E_{m,η}(h) · exp(i·(2π/256)·⟨ω_m, h − c_m⟩)

    Q_m(h) = Σ_d κ^{axis}_{m,d} · sin²((π/256)(h_d − c_{m,d}))
           + Σ_r κ^{obl}_{m,r} · sin²((π/256)⟨a_{m,r}, h − c_m⟩)

    E_{m,η}(h) = ( clamp(exp(−Q_m(h)) − η, min=0) / (1 − η) )²

* 波态（宏观连续场）= κ ≡ 0 的纯载波原子，天然零吉布斯振铃；
* 粒态（孤立靶心/硬件特例）= ω ≡ 0 的纯包络原子，支持尺度由 κ 自定，远处严格真空；
* 二者仍是同一公式 ψ_m，故「波粒二象」不需要任何缝合。

铁律：
  1. 零激活函数：非负约束统一 `torch.clamp(..., min=0.0)`，包络严格用乘法平方；
  2. 零计数/频次：一切训练入口先经 `canonicalize_unique_samples` 去重 + 字典序排序，
     打乱顺序、重复复制 100 次得到的参数逐 bit 完全一致；
  3. 环面严格周期：`snap_to_torus_lattice` 把 ω/a 整格化后，h → h + 256z 的误差严格为 0；
  4. 推理只用 (u, v)：`forward` 只读闭式谱载荷 `weights`，训练期账本可一键剥离。

模块边界（v2.2.2 结构整理）：
  * 本模块 —— 唯一基元的前向 / 持久化 / 样本规范化（`TorusWavepacketLayer`）；
  * `wavepacket_trainer.py` —— 反向扩散重整化结晶训练器；
  * `wavepacket_algebra.py` —— 合并 / 增量 / 擦除三律代数算子。
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
'''

TRAINER_HDR = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2 支柱 5 —— 反向扩散重整化训练器（Wavepacket Trainer）
==================================================================
多尺度退火（σ 从粗到细）+ 残差驱动孕育 + VarPro 可微精调 + 格点结晶。

* 孕育完全确定性（残差投影打分，无随机猜测、无计数、无样本重复加权）；
* 每颗新波包都在**当前扩散水平**的一步闭式 VarPro 误差下与全体候选公平竞争；
* σ = 0 收口时执行 `snap_to_torus_lattice`，此后 h → h + 256z 严格零误差。

模块边界（v2.2.2 结构整理）：本模块只负责「如何孕育 / 精调原子」；
原子本体、前向与持久化在 `wavepacket_layer.py`，三律代数算子在 `wavepacket_algebra.py`。
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .wavepacket_layer import (
    PI_OVER_MOD,
    TWO_PI_OVER_MOD,
    _MIN_GATE_SUPPORT,
    _MIN_SLICE_SUPPORT,
    _TINY,
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)
'''

ALGEBRA_HDR = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2 支柱 5 —— 波包代数生命周期算子（Wavepacket Algebra）
=================================================================
无序合并 `merge_wavepacket_layers` / 增量灌入 `incremental_update` /
双模式精准擦除 `unlearn_wavepacket_samples`。

三律严格保持：交换律（约束集与原子并集均规范排序）、结合律（并集可结合）、
幂等律（同坐标同位移的约束与同几何签名的原子在规范化阶段彻底去重）。
全流程零计数、零频次、零时序依赖、零激活函数。

模块边界（v2.2.2 结构整理）：纯代数算子，只依赖 `wavepacket_layer` 的基元。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .wavepacket_layer import (
    PI_OVER_MOD,
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)
'''

FACADE = '''#!/usr/bin/env python3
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
'''

body_layer = seg(WP, 35, 522)
old_feat = "        h64 = h.to(torch.float64)"
new_feat = "        h64 = h.to(dtype=torch.float64, device=self.device)"
assert body_layer.count(old_feat) == 1
body_layer = body_layer.replace(old_feat, new_feat)
body_trainer = seg(WP, 523, 1772)
body_alg = seg(WP, 1775, 2172)
assert "_packet_key" in body_alg
body_alg = body_alg.replace("_packet_key", "packet_key")
old_np = (
    "    import numpy as np\n"
    "\n"
    "    def blob(t: torch.Tensor) -> bytes:\n"
    "        return np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()\n"
)
new_np = (
    "    def blob(t: torch.Tensor) -> bytes:\n"
    '        return t.detach().to("cpu").contiguous().numpy().tobytes()\n'
)
assert old_np in body_alg
body_alg = body_alg.replace(old_np, new_np)

write("penrose_v2/wavepacket_layer.py", LAYER_HDR + "\n" + body_layer)
write("penrose_v2/wavepacket_trainer.py", TRAINER_HDR + "\n" + body_trainer)
write("penrose_v2/wavepacket_algebra.py", ALGEBRA_HDR + "\n" + body_alg)
write("penrose_v2/wavepacket_mpu.py", FACADE)

# ============================================================================ #
# B. test_remote.py 拆分
# ============================================================================ #
TR = read_lines("test_remote.py")
assert TR[12].startswith("from __future__"), TR[12]
assert TR[14].startswith("import argparse"), TR[14]
assert TR[68].strip() == ")", TR[68]
assert TR[70].startswith("REPORT_ROOT"), TR[70]
assert TR[73].startswith("def _device"), TR[73]
assert TR[83].startswith("def _task_specs"), TR[83]
assert TR[96].startswith("def _to_samples"), TR[96]
assert TR[102].startswith("def _vacuum_probe"), TR[102]
assert TR[278].startswith("def _perturb"), TR[278]
assert TR[300].startswith("    return torus_add("), TR[300]
assert TR[303].startswith("def _exp_1b"), TR[303]
assert TR[449].startswith("def pairwise_min_distance"), TR[449]
assert TR[457].startswith("def _exp_2"), TR[457]
assert TR[903].startswith("def _exp_3"), TR[903]
assert TR[1770].startswith("def _exp_4"), TR[1770]
assert TR[1806].startswith("def _v22_rel"), TR[1806]
assert TR[2582].startswith("def _exp_5"), TR[2582]
assert TR[3154].startswith("def _exp_6"), TR[3154]
assert TR[3193].startswith("def _sha256_of_self"), TR[3193]
assert TR[3200].startswith("def main"), TR[3200]
assert TR[3289].startswith('if __name__ == "__main__"'), TR[3289]

PRELUDE = seg(TR, 15, 69).replace("    _packet_key,\n", "    packet_key,\n")
assert "_packet_key" not in PRELUDE


def stage_header(doc: str, extra_imports: str = "") -> str:
    return (
        "#!/usr/bin/env python3\n"
        "# -*- coding: utf-8 -*-\n"
        f'"""{doc}"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        f"{PRELUDE}\n"
        f"{extra_imports}"
    )


COMMON = (
    "#!/usr/bin/env python3\n"
    "# -*- coding: utf-8 -*-\n"
    '"""\n'
    "Penrose v2.2 六阶段验证公共辅助（tests/common.py）\n"
    "=================================================\n"
    "设备选择 / 任务规格 / 样本构造 / 环面扰动 / 报告根目录。\n"
    "\n"
    "本模块只做无副作用的纯辅助，绝不注入任何合成状态或伪造指标：\n"
    "所有阶段模块直接 `from tests.common import ...` 复用，保证同一份口径。\n"
    '"""\n'
    "\n"
    "from __future__ import annotations\n"
    "\n"
    f"{PRELUDE}\n"
)

write(
    "tests/__init__.py",
    '"""Penrose v2.2 分阶段验证套件（每阶段一个独立模块，CLI 入口仍是根目录 test_remote.py）。"""\n',
)
write("tests/common.py", COMMON + "\n" + seg(TR, 71, 100) + "\n\n\n" + seg(TR, 279, 301))

write(
    "tests/stage1.py",
    stage_header(
        "Penrose v2.2 Stage 1 —— 数学原理闭环（冷启动弹性插拍 + 多端合并 + 可逆抹除）。",
        "from tests.common import _task_specs, _to_samples\n",
    )
    + "\n"
    + seg(TR, 101, 277)
    + "\n\n\n"
    + seg(TR, 304, 455),
)
write(
    "tests/stage2.py",
    stage_header(
        "Penrose v2.2 Stage 2 —— 环面旋转位平面索引大规模压测（真邻居召回率 / 读页上界）。",
        "from tests.common import _perturb\n",
    )
    + "\n"
    + seg(TR, 456, 573),
)
write(
    "tests/stage3.py",
    stage_header(
        "Penrose v2.2 Stage 3 —— 真实 math/code 字节流独立训练 + 舒尔补合并零遗忘 + 多步链压 1 拍捷径。"
    )
    + "\n"
    + seg(TR, 574, 1081),
)
write(
    "tests/stage4.py",
    stage_header(
        "Penrose v2.2 Stage 4 —— v2.1 四支柱定量验证（位平面森林 / 仿射半格 / 零碰撞 / 端到端 / 预览）。"
    )
    + "\n"
    + seg(TR, 1082, 1801),
)
write(
    "tests/stage5.py",
    stage_header(
        "Penrose v2.2 Stage 5 —— 环面相干波包 W1..W4（全光谱综合 / 波粒统一 / 数学铁律 / 闭环读写）。"
    )
    + "\n"
    + seg(TR, 1802, 2607),
)
stage6_body = seg(TR, 2608, 3191)
assert "_packet_key" in stage6_body
stage6_body = stage6_body.replace("_packet_key", "packet_key")
write(
    "tests/stage6.py",
    stage_header(
        "Penrose v2.2 Stage 6 —— 统一闭环引擎契约 + 波包合并/增量/擦除代数 + v2.1 三 Bug 回归。",
        "from tests.common import REPORT_ROOT\n"
        "from tests.stage5 import (\n"
        "    _v22_machine,\n"
        "    _v22_output_states,\n"
        "    _v22_run_episode,\n"
        "    _v22_sequence_pairs,\n"
        "    _v22_task_label,\n"
        ")\n",
    )
    + "\n"
    + stage6_body,
)

CLI = (
    "#!/usr/bin/env python3\n"
    "# -*- coding: utf-8 -*-\n"
    '"""\n'
    "Penrose v2.2.1 远端 A100 六阶段验证主入口（薄 CLI）\n"
    "=================================================\n"
    "  python test_remote.py --stage 1   数学原理闭环（冷启动弹性插拍 + 多端合并 + 可逆抹除）\n"
    "  python test_remote.py --stage 2   环面旋转位平面索引压测（大 N 召回率 / 读页数）\n"
    "  python test_remote.py --stage 3   真实 math/code 字节流独立训练 + 舒尔补合并零遗忘\n"
    "  python test_remote.py --stage 4   v2.1 四支柱定量验证（森林 / 半格 / 零碰撞 / 端到端）\n"
    "  python test_remote.py --stage 5   v2.2 波包 W1..W4（全光谱 / 波粒统一 / 数学铁律 / 闭环）\n"
    "  python test_remote.py --stage 6   v2.2.1 统一闭环引擎 + 波包代数三律 + v2.1 三 Bug 回归\n"
    "\n"
    "实现按阶段拆分在 `tests/stage1..6.py`；本入口只负责参数解析、调度与 report.json 落盘。\n"
    "本脚本只读取真实的模型输出并如实落盘，绝不注入任何合成状态或手工编造指标。\n"
    '"""\n'
    "\n"
    "from __future__ import annotations\n"
    "\n"
    "import argparse\n"
    "import json\n"
    "import os\n"
    "import sys\n"
    "import time\n"
    "from typing import Dict\n"
    "\n"
    "import torch\n"
    "\n"
    "from tests.common import REPORT_ROOT, _device\n"
    "from tests.stage1 import _exp_1a, _exp_1b\n"
    "from tests.stage2 import _exp_2\n"
    "from tests.stage3 import _exp_3\n"
    "from tests.stage4 import _exp_4\n"
    "from tests.stage5 import _exp_5\n"
    "from tests.stage6 import _exp_6\n"
    "\n"
)
write(
    "test_remote.py",
    CLI
    + "\n"
    + seg(TR, 3194, 3198)
    + "\n\n\n"
    + seg(TR, 3201, 3287)
    + "\n\n\n"
    + seg(TR, 3290, 3291),
)
print("[DONE] v2.2.2 结构整理代码生成完毕。")


