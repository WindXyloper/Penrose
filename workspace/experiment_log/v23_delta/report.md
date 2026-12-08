# Penrose v2.3-delta（M1）实验报告

* device=`cpu`　wall=281.336 s　gate_rc=`0`

## M1-1 统一自组织世界流形

### 判据

* `unified_single_field` = **True**
* `training_recovery_100pct` = **True**
* `heldout_dog_diet_milk` = **True**
* `heldout_owl_motion_fly` = **True**
* `cross_property_zero_crosstalk` = **True**
* `cold_wolf_anneal_off_fails_vacuum_trap` = **False**
* `cold_wolf_zero_shot_diet_milk` = **True**
* `cold_wolf_zero_shot_repro_viviparous` = **True**
* `cold_wolf_not_cat_or_dog_voice` = **True**
* `append_wolf_voice_zero_forgetting` = **True**
* `cold_stone_strict_vacuum` = **False**
* `order_100x_bitwise_invariant` = **True**

训练事实 **54** 条；统一场原子数 **424**；冷启动期间场零改动：**True**

### 逐轮 E/M 诊断

| round | atoms | alive | rel_err | 恢复 | E_before | E_after |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 438 | 357 | 0.136083 | 53/54 | - | - |
| 1 | 433 | 355 | 6.16469e-11 | 54/54 | 164.571 | 1098.91 |
| 2 | 424 | 378 | 1.24154e-07 | 54/54 | 3.40427e-17 | 513.785 |

### 留出与交叉属性

* `dog_diet` → **喝奶**（err=0.150389, norm=95.8497）
* `owl_motion` → **飞**（err=38.2672, norm=58.2335）
* `cat_motion` → **跑**（err=7.87866e-08, norm=96）
* `owl_diet` → **虫子**（err=8.5957e-10, norm=96）
* `fish_diet` → **浮游**（err=3.52088e-09, norm=96）
* `shark_diet` → **浮游**（err=3.53201e-09, norm=96）

### 冷启动狼 / 石头

| 实体 | 臂 | E_init | E_final | 归因率 | disp |
| --- | --- | --- | --- | --- | --- |
| 狼 | off | 7550.09 | 3072.69 | 0.593026 | 82.1652 |
| 狼 | on | 7550.09 | 3074.29 | 0.592814 | 150.539 |
| 石头 | stone | 9694.26 | 8740.4 | 0.0983937 | 160.463 |

| 冷启动查询 | 解码 | err | norm |
| --- | --- | --- | --- |
| off + 饮食 | **喝奶** | 70.8225 | 25.1775 |
| off + 繁殖 | **胎生** | 70.9133 | 25.0883 |
| off + 叫声 | **无声** | 95.9996 | 0.000447442 |
| on + 饮食 | **喝奶** | 54.9569 | 41.0431 |
| on + 繁殖 | **胎生** | 61.2525 | 34.7607 |
| on + 叫声 | **<VACUUM>** | inf | 0 |
| stone + 饮食 | **虫子** | 78.4096 | 18.1336 |

追加狼叫声后重训：恢复 **57/57**，猫=喵、狗=汪、狼=嚎

100× 乱序复制：恢复 **54/54**，权重逐 bit 相同 **True**，预测不一致数 **0**

## M1-2 版本化知识半格 + 假沙皇孤岛

### 判据

* `commutative_S1_plus_S2` = **True**
* `unload_S2_restores_S1_bitwise` = **True**
* `vote_100x_idempotent` = **True**
* `vote_collapsed_to_one_constraint` = **True**
* `hoax_residual_far_above_true` = **True**
* `island_zero_external_support` = **True**
* `island_signature_physical` = **True**
* `debunk_island_atoms_exact_zero` = **True**
* `debunk_hoax_atoms_exact_zero` = **False**
* `debunk_world_lossless_bitwise` = **False**
* `debunk_world_lossless_within_1e-6` = **True**
* `orphan_alarm_triggered` = **True**

### 模块规模

| 模块 | 事实数 |
| --- | --- |
| S1_bio | 54 |
| S2_astro | 12 |
| S_hoax | 3 |
| S_hoax_vote | 100 |
| S_derived | 3 |
| S_debunk | 1 |

S1 子提交层数 **8**；全场原子 **80**（rel_err 2.12748e-10）；S1 单独 **54**；辟谣后 **88**（rel_err 2.19806e-10）

### 100× 刷票与孤岛审计

* S_hoax 生效约束数 = **1**（3 孤岛 + 1 条坍缩后的刷票事实）
* 真事实残差均值 = 320.985；假事实残差 = 5187.41（**16.1609×**）

| 模块 | 事实数 | 外部支撑率 | 孤岛真空率 | 矛盾能量 |
| --- | --- | --- | --- | --- |
| S1_bio::兔 | 7 | 0.571429 | 0 | 10661.4 |
| S2_astro | 12 | 0 | 1 | 0 |
| S_hoax | 3 | 0 | 1 | 0 |

### 无损辟谣与级联孤儿

* 孤岛原子范数（辟谣后，共 3 颗）= `[0.0, 0.0, 0.0]`；刷票原子（1 颗）= `[39.799514]`
* 无损性：逐 bit 与干净基线相同 = **False**（不一致 49 条，max_abs_diff = 1.206e-09）；额外挂载勘误层的位移 = 4.31533e-09（不一致 66 条）
* 前提场强 辟谣前 → 后：[96.0, 96.0] → [14.197, 14.197]
* 孤儿报警：`orphan_alarm` = **True**，真空前提数 = 0

## M1-3 路线 1 无过滤 S3 + 零手工 S1

### 判据

* `s1_zero_manual_training_100pct` = **True**
* `oov_tokens_absent_from_s1` = **True**
* `noise_tokens_stored_in_s3` = **True**
* `act1_xiaoming_diet_bread` = **True**
* `act1_xiaoming_energy_low` = **True**
* `act1_xiaoming_mood_anxious` = **True**
* `act1_noise_query_vacuum` = **True**
* `act1_brace_closure` = **True**
* `act1_s3_off_ablation_vacuum` = **True**
* `act2_dual_entity_no_crosstalk` = **True**
* `act3_xiaohong_bitwise_untouched` = **True**
* `act3_overwrite_switches_state` = **True**
* `act4_reset_returns_vacuum` = **True**

底座 S1：18 条事实恢复 **18/18**；概念数 5；OOV 缺席 **True**

### 第 1 幕（无过滤入库 + 单实体）

S3 入库 token：`['{', '嗯', '小明', '很', '饥饿', '啊', '}']`（波包数 **7**）

| 查询 | 解码 | err | norm | S3 唤醒范数 |
| --- | --- | --- | --- | --- |
| xiaoming_diet | **想吃面包** | 9.78702e-10 | 96 | 305.915 |
| xiaoming_energy | **不精力充沛** | 4.07932e-10 | 96 | 305.915 |
| xiaoming_mood | **焦躁** | 1.72798e-09 | 96 | 305.915 |
| noise_diet | **<VACUUM>** | inf | 0 | 128 |
| brace_closure | **}** | 1.72798e-09 | 96 | 357.856 |
| ablation_diet | **<VACUUM>** | inf | 0 | 0 |

### 第 2 幕（双 OOV 实体并发）

| 查询 | 解码 | norm |
| --- | --- | --- |
| xiaoming_diet | **想吃面包** | 96 |
| xiaoming_action | **找食物** | 96 |
| xiaohong_diet | **不想吃面包** | 96 |
| xiaohong_action | **想睡觉** | 96 |

### 第 3 幕（单槽覆写）

擦除颗数 = 1，S3 包数 = 8

| 查询 | 解码 | norm |
| --- | --- | --- |
| xiaoming_diet | **不想吃面包** | 96 |
| xiaoming_energy | **精力充沛** | 96 |
| xiaohong_action | **想睡觉** | 96 |

### 第 4 幕（reset 归零）

| 查询 | 解码 | norm |
| --- | --- | --- |
| xiaoming_diet | **<VACUUM>** | 0 |
| xiaohong_action | **<VACUUM>** | 0 |
