# Penrose v2.3-beta 机理深挖报告（B1 / B2-A / B2-B / B3-A / B3-B）

- 设备：`cpu`　维度 D = 16　η = 0.05
- 墙钟：18.616 s　门禁：`gate_rc = 0`

## B1-1 原生 `run_episode` 复现 V1-B

- 40 条：**40/40**（训练 24/24 / held-out 8/8 / OOV 8/8），拍数 [11, 11]，帧完整 40/40，`max_idle_drift = 0.0`
- S3 波包数：[1]；关 S3 消融：28/40
- 判据：`{"train_24_of_24": true, "held_out_8_of_8": true, "oov_8_of_8": true, "zero_idle_drift": true, "no_timeouts": true, "frames_all_ok": true, "single_ctx_packet_per_episode": true, "ablation_eq_b_all_wrong": true, "ablation_ne_b_all_right": true}`

## B1-2 4 字节双变量并发（同会话 2 颗 S3 + 动态指针）

- 常规组合：**56/56**（假阳性 0）
- 硬干扰 16 条：**16/16**，假阳性 **0**
- 纯 OOV 16 条：**16/16**
- 同符号并存 4 条：**4/4**
- 每回合 S3 波包数：[2]，拍数 [15, 15]，帧完整 92/92，`max_idle_drift = 0.0`
- 关 S3 消融（真阳性）：0/32
- 判据：`{"regular_all_correct": true, "hard_interference_zero_false_positive": true, "hard_interference_all_correct": true, "oov_all_correct": true, "same_symbol_all_correct": true, "two_ctx_packets_per_episode": true, "zero_idle_drift": true, "no_timeouts": true, "frames_all_ok": true, "ablation_all_true_positives_fail": true}`

## B1-3 跨回合选择性覆写（`erase(slot) + commit(slot)`）

- 选择性擦除删除颗数：1，另一槽位逐 bit 不变：True
- 反例证据（不擦除重读同几何）：`{"first_ticks": 15, "second_ticks": 64, "second_timeout": true, "second_commit_modes": ["replaced_by_key", "flag_pulse"], "second_emitted": []}`
- 判据：`{"turn1_two_packets": true, "turn1_queries_correct": true, "selective_erase_removed_exactly_one": true, "slot1_packet_bitwise_untouched": true, "turn2_slot0_matches_new": true, "turn2_slot0_forgets_old": true, "turn2_slot1_intact": true, "turn2_two_packets": true, "zero_idle_drift": true}`

## B2-A 宽支撑波包的 stiffness_gain 相图

- 刚度锚点 6 条（已排除 P2 旧路径 2 条）

| gain | hub 位移 | z1 位移 | P1 保留 | P1 最大误差 | P2 到位 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| rigid_overwrite | 0.000 | 0.000 | 0/3 | 30.017 | False |
| gain_0 | 23.791 | 11.225 | 0/3 | 1.000 | True |
| gain_2 | 26.019 | 12.530 | 0/3 | 1.000 | True |
| gain_10 | 27.313 | 12.530 | 0/3 | 1.000 | True |
| gain_50 | 27.331 | 12.530 | 0/3 | 1.000 | True |
| gain_200 | 28.653 | 11.576 | 0/3 | 1.000 | True |
| gain_1000 | 28.653 | 11.576 | 0/3 | 1.000 | True |

- 判据：`{"baseline_p1_within_pin_scale": true, "baseline_p2_not_y_new": true, "rigid_overwrite_degrades_p1": true, "gain200_p1_within_pin_scale": true, "gain200_p2_corrected": true, "p1_err_non_increasing_with_gain": true, "hub_displacement_grows_with_gain": true}`

## B2-B 2 跳上游穿透（z2 / z3 双高刚度）

- 刚度采样（entry/z1/z2/z3/y_new）：`[6.408512954441824, 6.408512954441824, 306.37889073660006, 306.3788907366001, 63.160399192499]`

| gain | z1 位移 | z2 位移 | z3 位移 | P1_mid | P1_end | P2→y_new 误差 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| gain_0 | 8.307 | 15.969 | 25.573 | 2/2 | 3/3 | 0.000 |
| gain_300 | 11.358 | 23.622 | 27.000 | 2/2 | 3/3 | 0.000 |

- 零频次审计：`{"max_stiffness_delta": 0.0, "chain_bitwise_equal": true}`
- 判据：`{"baseline_p1_mid_2_of_2": true, "baseline_p1_end_3_of_3": true, "baseline_p2_goes_y_old": true, "gain300_p2_reaches_y_new": true, "gain300_upstream_moves_most": false, "zero_frequency_delta_zero": true, "zero_frequency_chain_bitwise": true}`

## B3-A Post-LASSO 无偏重解 vs 纯 FISTA

| 方案 | rel_err | 擦除 B 后 norms | 与独立 A 相对差 | int8 IO |
| :--- | :---: | :--- | :---: | :---: |
| fista | 3.815e-03 | `{"f": 35.88426110729343, "e": 39.88848897905828, "d": 47.799198929703756, "junk_1": 0.0, "g": 0.0, "junk_2": 0.0}` | 2.965e-16 | True |
| debiased_ridge_1e-10 | 3.423e-10 | `{"f": 35.9999999917208, "e": 39.999999991132974, "d": 47.99999998087332, "junk_1": 0.0, "g": 0.0, "junk_2": 0.0}` | 0.000e+00 | True |
| debiased_ridge_1e-12 | 3.423e-12 | `{"f": 35.999999999917215, "e": 39.99999999991135, "d": 47.99999999980872, "junk_1": 0.0, "g": 0.0, "junk_2": 0.0}` | 0.000e+00 | True |

- 判据：`{"fista_rel_err_around_3e_3": true, "debiased_rel_err_lt_1e_10": true, "default_ridge_1e_10_floor_is_ridge": true, "debiased_kills_g_and_junk_exactly": true, "debiased_keeps_d_e_f": true, "debiased_erase_B_matches_A": true, "debiased_erase_A_matches_B": true, "debiased_commutativity": true, "debiased_idempotency": true, "debiased_associativity": true}`

## B3-B 近共线干扰原子凋亡临界曲线

| shift | col_cos | cond | rank | ‖W_d‖ | ‖W_junk‖ | 凋亡 | rel_err |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 64.0 | 0.000000 | 4.889 | 6 | 48.0000 | 0.0000 | True | 2.580e-10 |
| 32.0 | 0.632456 | 133.415 | 6 | 48.0000 | 0.0000 | True | 2.580e-10 |
| 16.0 | 1.000000 | 2.173 | 5 | 48.0000 | 0.0000 | True | 2.580e-10 |
| 8.0 | 1.000000 | 2.195 | 5 | 29.7308 | 23.3057 | False | 2.063e-10 |
| 4.0 | 1.000000 | 2.244 | 5 | 25.4591 | 23.9556 | False | 1.964e-10 |
| 2.0 | 1.000000 | 2.262 | 5 | 24.3653 | 23.9972 | False | 1.941e-10 |
| 1.0 | 1.000000 | 2.267 | 5 | 24.0913 | 23.9998 | False | 1.935e-10 |
| 0.5 | 1.000000 | 2.268 | 5 | 24.0228 | 24.0000 | False | 1.934e-10 |
| 0.0 | 1.000000 | 2.197 | 5 | 48.0000 | — | False | 2.580e-10 |

- 判据：`{"far_junk_apoptoses": true, "collinear_junk_shares_weight": true, "exact_same_key_is_deduplicated": true, "rel_err_always_lt_1e_9": true, "col_cos_monotone_increasing": true}`

## 诚实声明

1. 全部数字来自真实运行（本地 CPU，`--device cpu`），无人工填数；
2. 未达判据的项保留原始数值，未改判据、未调魔数；
3. B1 的三组实验全程 `machine.run_episode()`，外部零手动 `tick()` 循环；
4. B1-3 的「不擦除即重读同几何 ⇒ 自预充死锁」反例单独留证（`repeat_read_precharge_evidence`）。
