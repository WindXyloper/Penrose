> **归档说明（第 1 轮）**：本文件是 Stage-5 **第一轮**（`script_sha256 = dfdde351…`、`wall_seconds = 39.996`）
> 的回合汇报原稿，2026-12-05 从仓库根目录（原文件名 `penrose_v2.2_实验结果.md`）移入本归档目录。
> **当前权威结论请见同目录 `report.md` + `report_run3.json`**；本文件仅作历史留证，
> 其「交付物」表提到的 `probe_test_remote.py` / `preflight_*.py` 等一次性探针已按归档规范移除。

---


本地全量 Stage 5 已跑完、归档、审计通过并推送。以下是**原始实测证据**（零修饰），按铁律我会在此**结束回合**，等你切回 Plan Mode 做诊断。

## 1. 计划来源与执行方式

- 上下文确实被压缩了：Plan Mode 的批准方案就在 `F:\Penrose\penrose_v2.2.md`（23:59 写入，26.5 KB），我按其中的 Stage 5 施工图逐条实现。
- 远端确实连不上（`bridge_last.log` 最后一条是 `exclusive requires an unused approval for this workspace and GPU model`），按你的授权改为**本地 CPU**。
- **答案：这个实验完全能用本地 CPU 跑，全量 W1–W4 只用了 `wall_seconds = 39.996`**（W1 22.2 s + W2 4.6 s + W3 ≈6 s + W4 4.6 s），峰值内存 < 1 GB，无需 CUDA。

## 2. 交付物

| 文件 | 说明 |
| :--- | :--- |
| `penrose_v2/wavepacket_mpu.py` | 新增：`canonicalize_unique_samples` + `TorusWavepacketLayer`（features/forward/localized_forward/effective_coupling/solve_closed_form/snap_to_torus_lattice）+ `DiffusionWavepacketTrainer`（多尺度退火 + 残差孕育 + VarPro + 晶格结晶） |
| `test_remote.py` | 仅追加 `--stage 5` 与 `_exp_5`（W1–W4），stage 1–4 代码零改动，`--stage` 默认值仍为 1 |
| `workspace/experiment_log/v2_stage5/` | `report.json` + `report.md` + `probe_test_remote.py` + `preflight_wavepacket.py` + `preflight_closed_loop.py`（SHA-256 与报告 `_meta` 完全一致：`dfdde351…`） |
| `学术发现.md` | 追加发现 30–35（全部来自本次实测） |

## 3. 原始指标（`report.json`，未通过项如实列出）

**W1（D=64，512 训练 / 512 未见组合）— ✘**

| | 扩散波包 | 无扩散消融 | 位平面森林 |
| :--- | ---: | ---: | ---: |
| held-out 总误差 | **0.47525** | 0.56716 | 0.81971 |
| 纯载波分量 | **0.01027** | 0.01498 | 0.30711 |
| 斜向带 | 0.73574 | 1.05134 | 0.89389 |
| XOR | 0.55983 | 0.62576 | 1.00362 |

扩散消融差值 `+0.09192`（扩散更好）；噪声维 ω 清零率 0.93822（<0.95 门槛）。**纯载波通道比森林低 30 倍成立，斜向/XOR 未成立**。

**W2（D=32）— ✘**：宏观波 0.23072（门槛 0.08）、6 个尖刺靶心 **0.00607**（✔，int8 0.00724 ✔）、局域粒子 20 颗（✔）、`localized_vacuum_max_abs = 56.40235`（要求严格 0.0，✘）。

**W3 — ✘**：绕圈误差 **2.70e-13 ✔**、等效关联矩阵恒等式 **3.91e-13 ✔**、`mean_A_far_same 0.00717 > mean_A_diff 0.00052 ✔`；但乱序+50~100× 重复的零漂移只有 **1.79e-10 / 参数 1.89e-10**（门槛 1e-12，✘）。

**W4 — ✘**：停顿拍漂移 **0.0 ✔**；但训练闭环 **0/24**、held-out **0/8**，`emitted` 全空，`final_h` 锁死在 `[37,88,-19,0,-51,…]`（森林对照：训练 10/24、held-out 0/8）。

## 4. 从第一性原理定位到的四个真实缺陷（已写入发现 30–35）

1. **孕育贪心被平滑载波吸干预算** → 斜向/符号通道拿不到预算（W1 斜向 0.74 / XOR 0.56）。
2. **位平面森林是阶梯函数**，做连续场必然失败（XOR 分量误差 1.0036 > 1），只能做离散检索分工。
3. **`canonicalize` 组内取均值** 使零频次只到 1e-10（1 ULP 求和舍入被 VarPro 放大）；改「取首行」即可严格 bit 级。
4. **`h₀ == 0` 精确整数引脚判据** 让 ±1 误差灾难性传播（W4 全灭）——这是我违反了 v2.0 自己的容差域规范；同时**轴聚焦粒子 κ≈104 的支持半径约 14 格**，真空探针必然落进支撑，所以「真真空」需要按 `d_nn` 反解 κ 并禁止中间态在收口后保留。

## 5. Git

`ea9561f` 已提交并推送（`5117ed3..ea9561f master -> master`，工作树干净），`audit_integrity_gate.py` = `[AUDIT-GATE PASS]`。

**下一步请你切回 Plan Mode**：以上四项都是可诊断、可设计的结构性问题（尤其第 3、4 项各只需一处判据修正），我不在 Act Mode 自行改参重跑。