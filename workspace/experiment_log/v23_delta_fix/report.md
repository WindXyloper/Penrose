# Penrose v2.3-delta（M1）实验报告

* device=`cpu`　wall=348.904 s　gate_rc=`0`

## M1-1 统一自组织世界流形

### 判据

* `unified_single_field` = **True**
* `em_monotone_energy_non_increasing` = **True**
* `training_recovery_100pct` = **True**
* `heldout_dog_diet_milk` = **True**
* `heldout_owl_motion_fly` = **True**
* `cross_property_zero_crosstalk` = **True**
* `cold_wolf_anneal_off_fails_vacuum_trap` = **True**
* `cold_wolf_anneal_on_attributed` = **True**
* `cold_wolf_not_cat_or_dog_voice` = **True**
* `cold_wolf_zero_shot_diet_milk` = **True**
* `cold_wolf_zero_shot_repro_viviparous` = **True**
* `append_wolf_voice_zero_forgetting` = **True**
* `cold_stone_rejected_strict_vacuum` = **True**
* `order_100x_bitwise_invariant` = **True**

训练事实 **54** 条；统一场原子数 **446**；冷启动期间场零改动：**True**

### 逐轮 E/M 诊断

| round | atoms | alive | rel_err | 恢复 | E_before | E_after | 整轮采纳 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 438 | 317 | 0.136083 | 53/54 | - | - | - |
| 1 | 446 | 397 | 1.28718e-10 | 54/54 | 164.571 | 1.50218e-16 | True |
| 2 | 446 | 393 | 1.04029e-10 | 54/54 | 1.50218e-16 | 9.64749e-17 | True |

### 留出与交叉属性

* `dog_diet` → **喝奶**（err=23.4862, norm=73.1449）
* `owl_motion` → **飞**（err=60.0319, norm=39.9255）
* `cat_motion` → **跑**（err=7.25312e-10, norm=96）
* `owl_diet` → **虫子**（err=2.08818e-10, norm=96）
* `fish_diet` → **浮游**（err=4.43246e-10, norm=96）
* `shark_diet` → **浮游**（err=3.64535e-10, norm=96）

### 冷启动狼 / 石头

| 实体 | 臂 | E_init | E_final | 归因率 | disp | 归因 | 自解释 | 初值真真空 | 初值真空裕度(nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 狼 | off | 9216 | 9216 | 0 | 0 | False | 0/3 | True | 6.69075 |
| 狼 | on | 9216 | 3075.24 | 0.666315 | 164.084 | True | 2/3 | True | 6.69075 |
| 石头 | stone | 9216 | 9046.72 | 0.0183678 | 0 | False | 0/2 | True | 6.69075 |

| 冷启动查询 | 解码 | err | norm |
| --- | --- | --- | --- |
| off + 饮食 | **<VACUUM>** | inf | 0 |
| off + 繁殖 | **<VACUUM>** | inf | 0 |
| off + 叫声 | **<VACUUM>** | inf | 0 |
| on + 饮食 | **喝奶** | 38.511 | 59.6993 |
| on + 繁殖 | **胎生** | 31.7527 | 71.0898 |
| on + 叫声 | **<VACUUM>** | inf | 0 |
| stone + 饮食 | **<VACUUM>** | inf | 0 |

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
* `taxonomy_distinguishes_bio_astro_hoax` = **True**
* `debunk_island_atoms_exact_zero` = **True**
* `debunk_git_revert_lossless_bitwise` = **True**
* `debunk_apoptosis_pool_within_1e-6` = **True**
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

S1 子提交层数 **8**；全场原子 **80**（rel_err 0.112923）；S1 单独 **54**；辟谣后 **88**（rel_err 0.1095）

### 100× 刷票与孤岛审计

* S_hoax 生效约束数 = **1**（3 孤岛 + 1 条坍缩后的刷票事实）
* 真事实残差均值 = 294.062；假事实残差 = 5592.1（**19.0167×**）

| 模块 | 事实数 | 实体数 | 外部支撑率 | 模块内自洽率 | 模块自相矛盾能量 | 跨图矛盾能量 | 留一串扰(诊断) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1_bio::兔 | 7 | 1 | 0.714286 | 0 | 0 | 0 | 0 |
| S2_astro | 12 | 4 | 0 | 0.583333 | 0 | 0 | 6345.11 |
| S_hoax+S_hoax_vote | 4 | 2 | 0 | 0 | 0 | 5322.92 | 0 |

> 口径说明：**模块自相矛盾** = 同一实体同一查询给出两个不同答案（函数性违反，不可约能量 `‖v_y − v_y'‖²`）；**跨图矛盾** = 把该包事实并入主世界后，主世界对该实体的其余陈述已锁死坐标，故这条事实不可吸收的最小残差（真知识 ~0、伪事实 `‖v‖²` 量级、主世界从未提过的实体记 0 = 「未知」而非「说错」）；**留一串扰**只是诊断（宽原子在别的实体坐标上的应答），不参与判据。

### 无损辟谣与级联孤儿

* 孤岛原子范数（辟谣后，共 3 颗）= `[0.0, 0.0, 0.0]`；刷票原子（1 颗）= `[38.748287]`
* `apoptosis_pool` 模式（保留历史池）与干净基线：不一致 26 条，max_abs_diff = 9.44926e-10
* `git_revert` 模式（活跃提交并集）：场逐 bit 相等 = **True**，不一致 **0** 条，max_abs_diff = **0**
* 额外挂载勘误层的位移 = 4.2878e-09（不一致 66 条）
* 前提场强 辟谣前 → 后：[96.0, 96.0] → [0.0073, 0.0073]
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
| xiaoming_diet | **想吃面包** | 1.30563e-09 | 96 | 318.047 |
| xiaoming_energy | **不精力充沛** | 4.08609e-11 | 96 | 318.047 |
| xiaoming_mood | **焦躁** | 1.72798e-09 | 96 | 318.047 |
| noise_diet | **<VACUUM>** | inf | 0 | 128 |
| brace_closure | **}** | 1.72798e-09 | 96 | 323.949 |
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
