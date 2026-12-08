# Penrose v2.3-gamma-fix 实验报告

* device=`cpu`　D=16　eta=0.05　wall=13.737 s　gate_rc=`0`

## G1 退火引力 + 斥力（G-1 修复后）

### 判据

* `control_motionless_vacuum_trap` = **True**
* `control_analogy_fails` = **True**
* `peak_trap_blocks_repulsion` = **True**
* `treatment_enters_mammal` = **True**
* `treatment_leaves_cat_vacuum` = **True**
* `cat_probe_nonzero_at_true_cat` = **True**
* `peak_trap_cat_envelope_really_zero` = **True**
* `oblique_scaled_forward_exact` = **True**
* `treatment_reduces_energy` = **True**
* `dog_diet_zero_shot_milk` = **True**
* `cat_sound_zero_forgetting` = **True**
* `dog_sound_is_bark` = **True**
* `shark_diet_plankton_not_milk` = **True**
* `stone_diet_strict_vacuum` = **True**

### 状态与能量

| 臂 | z_int8 `dim0..7` | 能量 init→final | 哺乳距 | 喵包络 |
| --- | --- | --- | --- | --- |
| control | `[-32, -32, -32, -32, -32, -32, 64, 0]` | 16384.00 → 16384.00 | 135.76 | 0.0000 |
| peak_trap_annealed | `[16, 16, -64, -64, 58, 58, 64, 0]` | 16384.00 → 10240.13 | 67.88 | 0.0000 |
| treatment | `[64, 64, -66, -66, 9, 9, 64, -127]` | 16384.00 → 5461.33 | 0.00 | 0.0000 |
| shark | `[-65, -65, 64, 64, 16, 16, 64, 0]` | 16384.00 → 0.01 | 179.61 | 0.0000 |
| stone | `[6, 6, -64, -64, -64, -64, 64, 116]` | 16384.00 → 16384.00 | 82.02 | 0.0000 |

### 查询解码

| 查询 | 解码 | L2 误差 | norm | has_hit |
| --- | --- | --- | --- | --- |
| 猫_叫声_零遗忘 | **喵** | 0.000 | 128.000 | True |
| 狗_叫声 | **汪** | 0.000 | 128.000 | True |
| 狗_饮食_零样本类比 | **喝奶** | 0.000 | 128.000 | True |
| 狗_外表 | **有毛** | 0.000 | 128.000 | True |
| 鲨鱼_饮食_零幻觉 | **浮游** | 0.000 | 128.000 | True |
| 石头_饮食_严格真空 | **冷血** | 128.000 | 0.000 | False |
| 石头_外表_严格真空 | **冷血** | 128.000 | 0.000 | False |

F-1 斜波包单元断言：`M=3, R=2` 时 `max_abs_diff = 0.0`

## G2-A 8 实体冷启动（留一查询掩码 + Post-LASSO）

### 判据

* `training_recovery_100pct` = **True**
* `heldout_dog_diet_milk` = **True**
* `heldout_owl_motion_fly` = **True**
* `cat_motion_not_fly` = **True**
* `owl_diet_not_milk` = **True**
* `dog_motion_not_fly` = **True**
* `fish_shark_diet_not_milk` = **True**
* `order_invariance_all_queries` = **True**
* `erase_evidence_leaves_strict_vacuum` = **True**
* `erase_cat_keeps_dog_milk` = **True**

恢复率：**43/43**

| 查询 | 实体 | 期望 | 预测 | 留出 |
| --- | --- | --- | --- | --- |
| 外表 | 猫 | 有毛 | **有毛** | ✓ |
| 外表 | 兔 | 有毛 | **有毛** | ✓ |
| 外表 | 牛 | 有毛 | **有毛** | ✓ |
| 外表 | 狗 | 有毛 | **有毛** | ✓ |
| 外表 | 鱼 | 有鳞 | **有鳞** | ✓ |
| 外表 | 鲨 | 有鳞 | **有鳞** | ✓ |
| 外表 | 鸟 | 有羽 | **有羽** | ✓ |
| 外表 | 猫头鹰 | 有羽 | **有羽** | ✓ |
| 体温 | 猫 | 温血 | **温血** | ✓ |
| 体温 | 兔 | 温血 | **温血** | ✓ |
| 体温 | 牛 | 温血 | **温血** | ✓ |
| 体温 | 狗 | 温血 | **温血** | ✓ |
| 体温 | 鱼 | 冷血 | **冷血** | ✓ |
| 体温 | 鲨 | 冷血 | **冷血** | ✓ |
| 体温 | 鸟 | 温血 | **温血** | ✓ |
| 体温 | 猫头鹰 | 温血 | **温血** | ✓ |
| 繁殖 | 猫 | 胎生 | **胎生** | ✓ |
| 繁殖 | 兔 | 胎生 | **胎生** | ✓ |
| 繁殖 | 牛 | 胎生 | **胎生** | ✓ |
| 繁殖 | 狗 | 胎生 | **胎生** | ✓ |
| 繁殖 | 鱼 | 卵生 | **卵生** | ✓ |
| 繁殖 | 鲨 | 卵生 | **卵生** | ✓ |
| 繁殖 | 鸟 | 卵生 | **卵生** | ✓ |
| 繁殖 | 猫头鹰 | 卵生 | **卵生** | ✓ |
| 饮食 | 猫 | 喝奶 | **喝奶** | ✓ |
| 饮食 | 兔 | 喝奶 | **喝奶** | ✓ |
| 饮食 | 牛 | 喝奶 | **喝奶** | ✓ |
| 饮食 | 狗 | 喝奶 | **喝奶** | held |
| 饮食 | 鱼 | 浮游 | **浮游** | ✓ |
| 饮食 | 鲨 | 浮游 | **浮游** | ✓ |
| 饮食 | 鸟 | 虫子 | **虫子** | ✓ |
| 饮食 | 猫头鹰 | 虫子 | **虫子** | ✓ |
| 运动 | 猫 | 跑 | **跑** | ✓ |
| 运动 | 兔 | 跑 | **跑** | ✓ |
| 运动 | 牛 | 跑 | **跑** | ✓ |
| 运动 | 狗 | 跑 | **跑** | ✓ |
| 运动 | 鱼 | 游 | **游** | ✓ |
| 运动 | 鲨 | 游 | **游** | ✓ |
| 运动 | 鸟 | 飞 | **飞** | ✓ |
| 运动 | 猫头鹰 | 飞 | **飞** | held |
| 专项 | 猫 | 捕鼠 | **吃草** | ✗ |
| 专项 | 兔 | 吃草 | **吃草** | ✓ |
| 专项 | 牛 | 吃草 | **吃草** | ✓ |
| 专项 | 狗 | 守门 | **守门** | ✓ |
| 专项 | 鱼 | 潜泳 | **潜泳** | ✓ |
| 专项 | 鲨 | 潜泳 | **潜泳** | ✓ |
| 专项 | 鸟 | 啄木 | **啄木** | ✓ |
| 专项 | 猫头鹰 | 捕鼠 | **捕鼠** | ✓ |

结构性歧义组：`[{'query': '专项', 'entities': ['兔', '牛', '猫'], 'answers': ['吃草', '捕鼠']}]`

擦除：`{'dog_drop_surface_lineage_predicts': '喝奶', 'dog_drop_surface_plus_thermo_predicts': '喝奶', 'cat_fully_erased_dog_predicts': '喝奶'}`

注：G2-A 是**一轮静态行为反投 + Post-LASSO 稀疏编译**（不是多轮 E/M 迭代引力）。

## G2-B `±127` 溢出边界

### 判据

* `D16_sparse_low_k_no_overflow` = **True**
* `D16_sparse_beats_dense_for_k_ge_4` = **True**
* `D16_sparse_degrades_at_high_k` = **True**
* `D16_dense_not_better_than_sparse` = **True**
* `D16_sparse_overflow_lower_than_dense` = **True**
* `D16_wavepacket_probe_not_trivial` = **True**
* `D32_sparse_low_k_no_overflow` = **True**
* `D32_sparse_beats_dense_for_k_ge_4` = **True**
* `D32_low_k_full_wavepacket_recall` = **True**
* `D32_sparse_degrades_at_high_k` = **True**
* `D32_dense_not_better_than_sparse` = **True**
* `D32_sparse_overflow_lower_than_dense` = **True**
* `D32_wavepacket_probe_not_trivial` = **True**

**臂 × K 溢出率 / 线性召回率（torus）**

| 臂 | D | K=2 | K=4 | K=8 | K=12 | K=16 | K=24 | K=32 | K* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D16_dense_hadamard_A32 | 16 | 0.000/1.000 | 0.156/0.688 | 0.270/0.523 | 0.371/0.318 | 0.457/0.395 | 0.562/0.352 | 0.590/0.262 | 4 |
| D16_sparse_dual_axis_A48 | 16 | 0.000/1.000 | 0.008/0.906 | 0.023/0.789 | 0.055/0.661 | 0.129/0.445 | 0.160/0.432 | 0.246/0.377 | 4 |
| D32_dense_hadamard_A32 | 32 | 0.000/1.000 | 0.156/0.688 | 0.297/0.469 | 0.371/0.240 | 0.453/0.352 | 0.535/0.258 | 0.615/0.205 | 4 |
| D32_sparse_dual_axis_A48 | 32 | 0.000/1.000 | 0.000/1.000 | 0.000/0.961 | 0.004/0.927 | 0.016/0.871 | 0.039/0.714 | 0.014/0.764 | 8 |

**真实 η-包络探针召回 / 非成员假阳性率**

| 臂 | D | K=2 | K=4 | K=8 | K=12 | K=16 | K=24 | K=32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D16_dense_hadamard_A32 | 16 | 1.000(0.07) | 0.000(0.00) | 0.000(0.00) | 0.000(0.00) | 0.000(0.00) | 0.000(0.00) | 0.006(0.01) |
| D16_sparse_dual_axis_A48 | 16 | 0.938(0.24) | 0.797(0.30) | 0.617(0.30) | 0.443(0.27) | 0.316(0.28) | 0.216(0.31) | 0.129(0.14) |
| D32_dense_hadamard_A32 | 32 | 1.000(0.04) | 0.000(0.00) | 0.000(0.00) | 0.000(0.00) | 0.000(0.00) | 0.000(0.00) | 0.000(0.00) |
| D32_sparse_dual_axis_A48 | 32 | 1.000(0.17) | 0.969(0.28) | 0.875(0.33) | 0.766(0.42) | 0.633(0.40) | 0.510(0.34) | 0.486(0.35) |

注：`K = 2` 档密集臂在 `D=16` 上仍占优（1.0 vs 0.938）；判据只声明 `K ≥ 4` 的真实区间。

## G3 单机零作弊多峰分叉

### 判据

* `negative_control_collapses_to_debris` = **True**
* `ctx_a_outputs_00` = **True**
* `ctx_a_writes_nothing` = **True**
* `ctx_b_outputs_11` = **True**
* `ctx_b_writes_one_packet` = **True**
* `bare_outputs_00` = **True**
* `shared_prefix_states_bit_identical` = **True**
* `s3_off_ctx_b_falls_back_to_00` = **True**
* `stall_zero_drift` = **True**
* `flip_reaches_full_2bytes` = **True**
* `no_partial_flip` = **True**
* `reset_restores_00` = **True**

### 三回合原始结果

| 回合 | emitted | ticks | consumed | S3 包数 | timeout |
| --- | --- | --- | --- | --- | --- |
| ctx_a | **[0, 0]** | 20 | [0, 2, 3, 4] | 0 | False |
| ctx_b | **[1, 1]** | 20 | [1, 2, 3, 4] | 1 | False |
| bare | **[0, 0]** | 20 | [4, 2, 3, 4] | 0 | False |

前缀段逐 bit 相同：**True**　停顿最大漂移：`0.0`　关 S3 消融：`[0, 0]`　复位后：`[0, 0]`

### 弱微扰翻盆扫描

| amp | emitted | ticks |
| --- | --- | --- |
| 0 | [0, 0] | 20 |
| 1 | [0, 0] | 20 |
| 2 | [0, 0] | 20 |
| 4 | [0, 0] | 20 |
| 8 | [0, 0] | 20 |
| 12 | [0, 0] | 20 |
| 16 | [0, 0] | 20 |
| 24 | [0, 0] | 20 |
| 32 | [] | 64 |
| 36 | [1, 1] | 20 |
| 40 | [1, 1] | 20 |
| 48 | [1, 1] | 20 |
| 64 | [1, 1] | 20 |

`flip_amp_min = 36`　负对照：`{'num_rows_before': 2, 'num_rows_after': 1, 'merged_data_level': 0.0, 'legal_continuations': '0/2', 'collapsed_to_debris': True}`

