# Penrose v2.3-alpha 原理验证报告（V1 / V2 / V3）

- 设备：`cpu`　维度 D = 16　η = 0.05
- 墙钟：5.228 s　门禁：`gate_rc = 0`

## V1-A 微缩「他很饥饿 × 多动作场景联动 + 残差覆写 + 清空复原」

| 臂 | 跨场景首轮 | 幂等跳过 | 覆写后 | 覆写后包数 | 清空复原 | S3 继承 κ |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `treatment_inherited_kappa` | 4/4 | True | 4/4 | 2 | True | `[12, 12, 12, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]` |
| `control_point_write` | 0/4 | True | 0/4 | 2 | True | `[12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12]` |

- 判据：`{"treatment_cross_4_of_4": true, "control_cross_0_of_4": true, "treatment_idempotent": true, "treatment_overwrite_zero_growth": true, "treatment_overwrite_4_of_4": true, "treatment_reset_clean": true}`

## V1-B Stage-7 T2 `(m,a,b) → (a==b)^m` + 纯 OOV 符号

- 24 条训练组合：**24/24**
- 8 条 held-out 组合：**8/8**
- 8 条纯 OOV `(6, 7)`：**8/8**
- 40 条合计：**40/40**　S3 指认波包数：1
- `max_idle_drift = 0.0`，死锁超时 0 条，拍数 ∈ [11, 11]，顺序不变性 True
- A/B 消融（`ctx_field=None`）：28/40；`a==b` 错 12/12；`a!=b` 错 0/28

- 判据：`{"train_24_of_24": true, "held_out_8_of_8": true, "oov_8_of_8": true, "zero_idle_drift": true, "no_timeouts": true, "order_invariant": true, "ablation_all_eq_b_wrong": true, "ablation_all_ne_b_right": true}`

## V2 纯几何刚度弹性微链归因

- 刚度采样：`{"entry": 201.10445620426373, "z1_init": 201.10445620426373, "hub": 394.9972799624695, "y_new": 1.1044562042804278, "num_unique_anchors": 8}`

| 臂 | hub 位移 | 步位移改变量 | 能量 前 → 后 | P1 保留 | P2 纠错 | 绕行初值 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `control_no_stiffness` | 51.981 | 6.16, 48.39, 51.98 | 16384.04798595723 → 2792.2791453150835 | 3/3 | True | False |
| `treatment_geometric_stiffness` | 39.154 | 5.83, 33.99, 39.15 | 6471654.389024374 → 23527.37982285473 | 3/3 | True | True |
| `rigid_overwrite` | 0.000 | 0.00, 0.00 | None → None | 2/3 | True | False |

- 零频次审计：`{"duplicate_factor": 100, "uniq_rows_single": 8, "uniq_rows_duplicated": 8, "max_stiffness_delta": 0.0, "chain_bitwise_equal": true}`
- 判据：`{"baseline_p1_3_of_3": true, "baseline_p2_is_y_old": true, "treatment_p1_3_of_3": true, "treatment_p2_corrected": true, "treatment_hub_displacement_ge_20": true, "control_forgets_p1": false, "control_hub_displacement_lt_treatment": false, "zero_frequency_stiffness_delta_zero": true, "zero_frequency_chain_bitwise_equal": true}`

## V3 IO 等价三律 + 隐原子自动凋亡

| 项 | int8 IO 一致 | 相对场误差 | 绝对场差 | 探针数 |
| :--- | :---: | :---: | :---: | :---: |
| commutativity | True | 0.000e+00 | 0.000e+00 | 56 |
| associativity | True | 0.000e+00 | 0.000e+00 | 56 |
| idempotency | True | 0.000e+00 | 0.000e+00 | 56 |
| erase_B vs 独立 A | True | 2.965e-16 | 1.421e-14 | 40 |
| erase_A vs 独立 B | True | 1.483e-16 | 7.105e-15 | 40 |

- 擦除 B 后原子权范数：`{"f": 35.88426110729343, "e": 39.88848897905828, "d": 47.799198929703756, "junk_1": 1e-12, "g": 1e-12, "junk_2": 1e-12}`
- 擦除 A 后原子权范数：`{"f": 35.88426110871895, "e": 39.888488982568894, "d": 1e-12, "junk_1": 1e-12, "g": 47.79919895546046, "junk_2": 1e-12}`
- 判据：`{"commutativity_int8_equal": true, "commutativity_rel_err_le_1e_9": true, "associativity_int8_equal": true, "associativity_rel_err_le_1e_9": true, "idempotency_int8_equal": true, "idempotency_field_diff_le_1e_10": true, "erase_B_kills_g_and_junk": true, "erase_B_keeps_d_e_f": true, "erase_B_matches_independent_A": true, "erase_A_kills_d_and_junk": true, "erase_A_keeps_e_f_g": true, "erase_A_matches_independent_B": true}`

## 诚实声明

1. 本报告全部数字来自真实运行（本地 CPU，`--device cpu`），无任何人工填数；
2. 未达判据的项一律保留原始数值并在 `report.json` 里给出明细，绝未改动判据或阈值；
3. 与 `TO_ACT.md` 规格的每一处必要偏离都写在 `report.json` 的 `deviations` 字段里。
