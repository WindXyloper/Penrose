# Penrose v2.2 支柱 5 验证报告（Stage 5：环面相干波包 + 反向扩散结晶）

* **脚本**：`test_remote.py --stage 5 --device cpu`（`script_sha256` 见 `report_run5.json._meta`）
* **执行设备**：本地 CPU（远端 A100 不可达：`remote_bridge.py push` 返回 `workspace "Penrose" has no agents`）
* **总耗时**：`wall_seconds = 41.209`（W1 20.077+4.911+0.239 / W2 2.037 / W4 8.009 / W3 其余）
* **轮次**：**第五轮**（第 1/2/3/4 轮分别存档于 `round1_narrative.md` / `report_run2.json` /
  `report_run3.json` / `report_run4.json`；本轮原始件 `report_run5.json`，控制台记录 `run5_console.txt`）
* **账实一致**：本文件所有数字逐项抄自 `report_run5.json`，未做任何人工修改或四舍五入美化。

```
VERDICT = {"w1_wavepacket_beats_forest": true, "w2_wave_particle_unification": false,
           "w3_algebraic_laws": true, "w4_closed_loop_sequence": false, "all_pass": false}
```

## 五轮横向对照（原始值，不做归一化）

| 实验 | 关键指标 | 第 3 轮 | 第 4 轮 | **第 5 轮** |
| :--- | :--- | ---: | ---: | ---: |
| W1 | `heldout_total_rel_err` | 0.0287793 | 3.128e-05 | **3.12775e-05** ✔ |
| W1 | `heldout_oblique_rel_err` | 0.094902 | 1.027e-04 | **1.02666e-04** ✔ |
| W1 | `heldout_xor_rel_err` | 8.9203e-06 | 3.634e-06 | **3.63407e-06** ✔ |
| W1 | `packets` / `localized_packets` | 24 / 0 | 16 / 0 | **16 / 0** |
| W1 | `diffusion_ablation_delta` | −0.0264739 | +1.869e-04 | **+1.86940e-04** ✔ |
| W2 | `macro_heldout_rel_err` | 0.23847 | 0.094387 | **6.12470e-04** ✔ |
| W2 | `special_rel_err` | 0.32514 | 2.290e-04 | **2.29285e-04** ✔ |
| W2 | `localized_packet_count` | 2 | 0 | **6** ✔ |
| W2 | `localized_vacuum_max_abs` | 0.0 | **0.0** | **0.04139201** ✘ |
| W3 | `perm_dup` / `identity_err` | 0.0 / 6.44e-12 | 0.0 / 9.89e-13 | **0.0 / 9.88649e-13** ✔ |
| W4 | `train_rel_err` | 0.33125 | 0.026667 | **0.02155548** |
| W4 | `train/heldout` 正确率 | 0/24, 0/8 | 0/24, 0/8 | **0/24, 0/8** ✘ |
| W4 | `max_stall_drift` | 18.0 | **1.0** | **16.0** ✘ |
| — | `stage_pass` / `wall_seconds` | false / 53.761 | false / 85.1 | **false / 41.209** |

**本轮净变化**：W1 保持全绿且与第 4 轮逐位同量级；W2 由 1/6 冲到 **5/6**
（`macro` 改善 154 倍、粒子数 0→6），只剩「真空严格 0」一项；W3 保持全绿；
W4 拟合变好 23% 但**闭环离散性崩坏**（漂移 1→16，全部序列 32 拍内吐 7–8 个字符）。


---

## W1｜全光谱硬核综合场三方正面 PK（D = 64，512 训练 / 512 未见组合）——全绿

| 指标 | 扩散波包 | 无扩散消融 | 位平面森林 |
| :--- | ---: | ---: | ---: |
| train 相对误差 | 2.9168764e-05 | 2.1106559e-04 | 0.8124038 |
| **held-out 总误差** | **3.1277546e-05** | 2.1821747e-04 | 0.8197092 |
| held-out 波分量（dim0） | 2.1157312e-06 | 2.1076745e-06 | 0.3071097 |
| held-out 斜向带（dim1） | **1.0266584e-04** | 7.9305417e-05 | 0.8938933 |
| held-out XOR（dim2） | **3.6340673e-06** | 2.8938474e-04 | 1.0036191 |
| held-out 最大绝对误差 | 3.9818336e-03 | 2.8986276e-02 | 50.830707 |
| 波包数 / 严格有界支撑粒子数 | 16 / **0** | 16 / **0** | — |
| 聚焦波包数（任一维 κ>1e-3） | 3 | 3 | — |
| 噪声维 ω / a / κ 清零率（58 维） | **1.0 / 1.0 / 1.0** | **1.0 / 1.0 / 1.0** | — |
| 森林树数 | — | — | 2 |
| 耗时（s） | 20.077 | 4.911 | 0.239 |

* `diffusion_ablation_delta = +1.8693992e-04`（**扩散净收益为正**，第 3 轮为 −0.0265）；
* 五个断言全绿：`diffused_total_below_020`（3.13e-05）、`diffused_half_of_forest`
  （3.13e-05 < 0.40985）、`diffused_beats_forest_oblique`（1.03e-04 < 0.44695）、
  `diffused_beats_forest_xor`（3.63e-06 < 0.50181）、`noise_zero_frac_ok`（1.0 ≥ 0.95）；
* 与第 4 轮的关系：W1 的因果维是 8 点网格（间距 32 ⇒ Δ_d = 0.1464），远超扩散解析地板，
  几何 κ 与旧 κ 在这一场上自洽，因此结果逐位同量级——**这本身就验证了发现 41 的尺度公式
  在"真有离散层级"时与原公式等价。**

---

## W2｜波粒统一与真真空靶心（D = 32，262 训练样本）——5/6，仅真空一项未过

| 指标 | 实测值 | 门槛 | 判定 |
| :--- | ---: | ---: | :---: |
| 波包数 / 严格有界支撑粒子数 | 9 / **6** | ≥ 6 | ✔ |
| 聚焦波包数（任一维 κ>1e-3） | 6 | — | — |
| `macro_heldout_rel_err`（float64） | **6.1247017e-04** | < 0.08 | ✔ |
| `macro_heldout_rel_err_int8` | 1.1108151e-02 | < 0.12 | ✔ |
| `special_rel_err`（6 个尖刺靶心） | **2.2928489e-04** | < 0.05 | ✔ |
| `special_rel_err_int8` | 4.6155828e-03 | < 0.08 | ✔ |
| `localized_vacuum_max_abs` | **4.1392012e-02** | 严格 == 0.0 | ✘ |
| train 相对误差 | 7.0124760e-05 | — | — |
| 耗时（s） | 2.037 | — | — |

* 与第 4 轮（`macro 0.0944`、`localized 0`、`vacuum 0.0`）相比：
  **`macro` 改善 154 倍、粒子数 0→6**，代价是**真空从严格 0 变成 6.5e-04 残留包络**；
* 归因（发现 41）：Round-4 的 6 根假粒子是"2 轴 + 1 斜向"的 3 自由度细管（32 维里只有 2 维有界），
  靠"在连续随机维上强行给 κ≈43"才偶然在训练集里像粒子；Round-5 引入
  κ_d = −ln η / Δ_d 与「Δ_d 小于扩散地板即禁止门控」后，这些细管无法诞生，
  残差只能由 σ≤8 的**全维有界粒子**吸收 ⇒ `localized=6` + 宏观泄漏消失；
* 剩下的唯一缺口不在孕育逻辑，而在粒子强度公式
  `k_particle = −2 ln η / max(0.25, d_nn)`：`d_nn` 是"到**最近训练样本**的距离"，
  对孤立尖刺而言约等于 0（被 0.25 地板接管），它只保证训练集内部互不串扰，
  **不保证**在 ≥48 环面距的真空探针上严格归零。实测最坏探针点 Q≈2.60 < −ln0.05 = 2.996，
  残留包络 6.5e-04 × |W| = 64 ⇒ 0.0414。正确尺度应是「到最近**低残差（真空）样本**的距离」。

---

## W3｜Penrose 数学铁律（环面绕圈 / 零顺序零频次 / 等效稠密关联矩阵 A）——全绿

| 子测 | 实测值 | 门槛 | 判定 |
| :--- | ---: | ---: | :---: |
| 3a `wrap_max_abs_err`（128 点 × z∈[-2,2]⁶⁴） | **1.6342483e-13** | < 1e-11 | ✔ |
| 3b `perm_dup_max_abs_diff`（1351 行，含 50–100× 复制） | **0.0** | < 1e-12 | ✔ |
| 3b `perm_dup_param_max_abs_diff` | **0.0** | < 1e-12 | ✔ |
| 3c `identity_err`（`A @ v_u` vs `forward`） | **9.8864927e-13** | < 1e-11 | ✔ |
| 3c `mean_A_far_same`（5700 对） | 1.2607696e-02 | > 下一行 | ✔ |
| 3c `mean_A_diff`（33136 对） | 1.9671910e-08 | — | — |

* 远距同类共鸣 / 异类耦合 = `1.2607696e-02 / 1.9671910e-08 ≈ 6.41e+05 倍`（第 3 轮 494.8 倍）；
* **零顺序 / 零频次**仍是逐 bit 严格相等（`0.0`），几何门控改造未触碰 `canonicalize_unique_samples`。


---

## W4｜真 `stdin → WavepacketMPU → stdout` 多尺度时序闭环（D = 16）——0/3，闭环离散性回归

任务：3 字节 `[M, A, B]` → 1 字节 `Y = (1 if A==B else 0) ^ M`；24 条训练序列 / 8 条未见 held-out。

| 指标 | 波包 MPU | 位平面森林 |
| :--- | ---: | ---: |
| 训练闭环正确率 | **0.0（0/24）** | 0.25（6/24） |
| held-out 闭环正确率 | **0.0（0/8）** | 0.25（2/8） |
| 停顿拍最大漂移 | **16.0** | **0.0** |
| 转移样本（去重前/后） | 168 / 47 | 168 / 47 |
| 波包数 | 24 | — |
| 训练场相对误差 | **2.1555477e-02** | 1.4393608e-01 |
| 树数 | — | 2 |

* 训练场拟合从第 4 轮的 `0.026667` 降到 `0.021555`（好 23%），
  **但每条序列都在 `max_ticks=32` 内吐出 7–8 个字符**
  （例：`[0,2,2] → [1,1,1,1,1,1,1,1]`，`[0,3,4] → [1,1,1,1,0,1,0]`），
  即"发射后无法回到原点"——`stall_drift` 从 1.0 恶化到 16.0；
* 归因（发现 42）：η 只在最后一阶段生效（`eta_ref = eta_final if is_final else 0.0`），
  前 3 阶段包络不做真空截断。把 κ 由 104 软化到几何值（9.7 / 20.5）后，
  邻近层级残留的 5% 尾巴被闭式权重原样吸收 ⇒ 学到**平滑插值**而非**分段常量**，
  量化成 int8 步长后每拍 ±13/±16，永远回不到原点；
* 同一轮内的独立证据：位平面森林用**同一份** 47 个唯一样本、
  在 `train_rel_err = 0.1439`（比波包层更差）的条件下停顿漂移严格 0.0
  ⇒ 闭环仿真器无缺陷，波包层缺的是"离散分离度"，不是"拟合精度"。

---

## 本轮改动清单（仅 `penrose_v2/wavepacket_mpu.py`，未触碰封印核心与评测口径）

1. 新增 `_effective_support(w)`：N_eff = (Σw)²/Σw²（纯几何，零计数/零频次）；
2. 新增 `_geometric_kappa(u64, center, sigma, dims)`：κ_d = −ln η_final / Δ_d，
   并对 Δ_d < sin²(πσ_eff/256) 的维**返回未接受**（该维在本尺度下无层级可切）；
3. 门控族：`gate_dims_mag/pos` 加 N_eff ≥ 2 族守卫；`add_gated_family` 加
   N_eff(w_slice·‖r‖²) ≥ 1.5 切片守卫；二轴 `sub_dims` 同时并入
   `w_g·resid_mag` 与 `w_g·q_pos` 各 top-1；
4. 斜向带：`s_pairs` 保留前 2 对（不再第一个就 `break`）、每对给出 `c_star` 与 `c_sym`
   两个中心（`c_sym` 把 a_i/b_i 两维置 0 ⇒ 过原点的相等带），并补上
   「门控 × 斜向 × 切片内 top-1 载波」的联合候选。

---

## 复现命令

```
python audit_integrity_gate.py                 # 核心封印 + AST 反作弊（PASS）
python test_remote.py --stage 5 --device cpu   # 本地 CPU（41.2 s）
```

## 下一轮（Round-6）待办（Plan Mode 批准后执行，Act Mode 不得擅自改动）

| # | 目标 | 落点 | 判据 |
| :--- | :--- | :--- | :--- |
| 1 | W2 真空严格 0 | `_candidates` 候选 D 的 `k_particle`：把 d_nn 换成「到最近**低残差样本**的距离」 | `localized_vacuum_max_abs == 0.0` |
| 2 | W4 闭环离散性 | `fit` 的 `eta_ref` 与几何 κ 成对使用（真空截断不能只在末阶段） | `max_stall_drift == 0.0` 且 `train 24/24` |
| 3 | 总门槛 | `stage_pass == true`（W1–W4 全绿） | `report_run6.json` |

---

# Round-6（2026-12-05，`report_run6.json` / `run6_console.txt`，`wall = 47.813 s`）

**审批方案原文施工，零调参。** 三处纯几何修正全部落在 `penrose_v2/wavepacket_mpu.py`：

1. `k_particle` 半径封顶：`-2lnη/max(0.25, d_nn)` → `-2lnη/min(d_nn, 0.25)`（`d_eff = max(min(d_nn,0.25), 1e-4)`）；
2. `η_ref` 全阶段统一为 `η_final`（`fit` + `_refine_varpro` 各一处）；新增
   `_oblique_geometric_kappa`（κ_obl = −ln η/Δ_obl），与数据回归斜率并列参赛；
3. 切片族守卫改判 `N_eff(w_slice)`（切片本身铺在几个样本上）；切片内 2D 扫描增加「同向残差」
   `r_slice_pos` 分支（破 m=0/1 反号抵消）；σ>0 阶段把全维有界粒子（结晶 δ）的 `centers`/`κ`
   用快照回写方式**真冻结**（Adam 动量在 grad≡0 时仍会推动参数）。

## 结果对照

| 实验 | 门槛 | Round-5 | **Round-6** | 判定 |
| :--- | :--- | --: | --: | :-- |
| W1 `heldout_total_rel_err` | < 0.20 | 3.128e-05 | **6.395e-06** | ✔ |
| W1 `oblique / xor` | 各 < 一半森林 | 1.027e-04 / 3.634e-06 | **1.742e-05 / 4.508e-06** | ✔✔ |
| W2 `localized_vacuum_max_abs` | **== 0.0** | 0.041392 | **0.0** | ✔ |
| W2 `macro_heldout_rel_err` | < 0.08 | 6.125e-04 | **1.034e-05** | ✔ |
| W2 `special_rel_err` | < 0.05 | 2.293e-04 | **2.290e-04** | ✔ |
| W3 `perm_dup_max_abs_diff` | == 0.0 | 0.0 | **0.0** | ✔ |
| W4 `train_rel_err` | — | 0.021555 | **2.901e-04** | — |
| W4 训练闭环 | 24/24 | **0/24** | **24/24** | ✔ |
| W4 `max_stall_drift` | == 0.0 | 16.0 | **0.0** | ✔ |
| W4 heldout 闭环 | ≥ 7/8 | 0/8 | **6/8** | ✘ |

`stage_pass = false`（唯一未过项：`heldout_at_least_7_of_8`）。

## 剩余缺口（待 Plan Mode 诊断，Act Mode 未做任何试错性改动）

失败的两条 heldout 恰好都是 $(a,b)=(2,3)$：`[0,2,3]`（期望 0）与 `[1,2,3]`（期望 1），
`pin_trace` 均为 `t1:listen -> t2:stall(漂移 0.0) -> t3:listen -> t4:listen -> t5:emit(正确!)`
然后在 32 拍内继续吐到 8 个字符、`final_h` 停在 `[7,54,2,22,41]`（`h4=41` 落回 48 锚点、
`|h0|=7≤16` 仍是 listen 态）⇒ **发射本身是对的，是发射后的"归零复位"没把 `h4` 送回 0 锚点**。
其余 6 条（含 `[0,4,4]`、`[1,5,5]`、`[0,3,5]`、`[1,4,2]`、`[0,5,2]`、`[1,3,4]`）全部 5 拍内一次正确。

## 复现

```
python -m py_compile penrose_v2/wavepacket_mpu.py      # COMPILE_OK
python test_remote.py --stage 5 --device cpu --out-dir workspace\experiment_log\v2_stage5
# -> report.json（本目录已另存为 report_run6.json，控制台 run6_console.txt）
```

