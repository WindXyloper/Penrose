# Penrose v2.3-zeta 实证报告（缺口 6：真实公开语料）

* 生成时间（UTC）：`2026-12-11T07:44:48Z`
* 设备：`cpu` · torch `2.9.1+cu130` · 语料目录 `workspace\datasets\gap6_real_json`
* 真实语料清单（零合成）：`0df449ba665363a98c2cb375646aa82a7d3adfc8c6850a468e6d637db18d4cad`

## 语料规模（来自 manifest.json）

| 项 | 值 |
| --- | --- |
| `kg_facts_total` | 1897 |
| `kg_train_facts` | 1685 |
| `kg_transductive_tests` | 212 |
| `kg_relations` | 25 |
| `kg_train_entities` | 720 |
| `kg_inductive_entities` | 40 |
| `author_train_segments` | 180 |
| `author_test_segments` | 60 |
| `author_object_traps` | 60 |
| `kg_sha256` | 0df449ba665363a98c2cb375646aa82a7d3adfc8c6850a468e6d637db18d4cad |
| `authors_sha256` | b37f3605d2709bdccdab1207a6812856b482cb44fee55e06168669f0069a3a5a |

## G6-1 真实公开 KG 端到端基准

* 数据：训练 1685 条 / 留出关系测试 122 条 / 冷启动实体 40 个 / 关系 25 种 / 实体 720 个
* 图册编译：`rel_err = 0.275698`、分量 25（最大分量原子 566）、存活原子 2205/2480、稠密↔图册 `max_abs_diff = 4.547474e-13`、推理加速 `3.905710×`、编译 `49.393692 s`
* 叠加态目标 / L1 标定 / 逐键覆盖原子：目标口径 `superposed`、约束 1162 条（唯一键 1470）、`l1_group` 0.050000 → 0.001837、覆盖原子 1470 颗
* 留出关系 Top-1 `0.131148`（多数类基线 `0.286885`，记忆基线 `0.000000`，真空拒答率 `0.000000`）
* 叠加态多值口径：Top-1 (any-valid-gold) `0.131148` / Top-1 (strict-single-gold) `0.058824` / Top-3 (any-valid) `0.221311` / MRR `0.238535` / 留出键 122 个（多值 37，单值 85）
* S3 冷启动 Top-1 `0.080000`（多数类基线 `0.060000`，查询 50 条，实体 40 个）
* 版本半格：未触及分量 `0.000000` / 卸载回滚 `0.000000` / 反序交换律 `0.000000`（大模块）· 小模块反序 `0.000000`
* 辟谣：伪包跨图残差 `8.788591e+06` vs 正交真领域 `13772.224719` ⇒ 分离比 `638.138773`（误杀=False）

### 逐关系留出准确率

| 关系 | 测试数 | Top-1 |
| --- | --- | --- |
| `ConceptNet/AtLocation` | 7 | 0.000000 |
| `ConceptNet/CapableOf` | 3 | 0.000000 |
| `ConceptNet/HasA` | 3 | 0.000000 |
| `ConceptNet/HasProperty` | 10 | 0.000000 |
| `ConceptNet/IsA` | 4 | 0.000000 |
| `ConceptNet/ReceivesAction` | 11 | 0.090909 |
| `ConceptNet/UsedFor` | 2 | 0.000000 |
| `T-REx/field of work` | 1 | 0.000000 |
| `T-REx/genre` | 1 | 1.000000 |
| `T-REx/instrument` | 2 | 0.000000 |
| `T-REx/languages spoken, written or signed` | 2 | 0.000000 |
| `T-REx/place of birth` | 1 | 0.000000 |
| `T-REx/position held` | 1 | 0.000000 |
| `T-REx/religion` | 2 | 0.500000 |
| `T-REx/work location` | 6 | 0.166667 |
| `http://www.wikidata.org/prop/direct/P30` | 23 | 0.130435 |
| `http://www.wikidata.org/prop/direct/P36` | 12 | 0.000000 |
| `http://www.wikidata.org/prop/direct/P37` | 27 | 0.259259 |
| `http://www.wikidata.org/prop/direct/P47` | 4 | 0.500000 |

## G6-2 多尺度特征捕捉器（尺度消融）

| arm | 尺度 | 测试准确率 | 候选原子 | 精确凋亡 | 凋亡率 | 存活 | rel_err | 图册 max_abs_diff | 耗时 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `micro_only` | micro | 0.083333 | 16 | 0 | 0.000000 | 16 | 0.930759 | 0.000000 | 1.286577 |
| `meso_only` | meso | 0.333333 | 70 | 42 | 0.600000 | 28 | 0.744601 | 7.105427e-15 | 3.307136 |
| `macro_only` | macro | 0.500000 | 30 | 4 | 0.133333 | 26 | 0.627819 | 2.664535e-14 | 4.769062 |
| `all_scales_unified` | micro,meso,macro | 0.583333 | 182 | 87 | 0.478022 | 95 | 0.436632 | 1.136868e-13 | 9.979461 |

## G6-3 「鲁迅的文章是鲁迅写的」

* 零泄露：作者名出现 `0` 次 / 跨作品重叠违规 `0` 次 / 训练 180 段 / 测试 60 段 / 物象陷阱 60 条
* 跨作品未见选段归属准确率 `0.583333`（鲁讯召回 `0.500000`，随机基线 `0.333333`）逐类召回 {'朱自清': 0.8, '郁达夫': 0.45, '鲁迅': 0.5}
* 文风/物象解耦：`meso+macro` 锁定质量占比 `0.993869`（micro `0.006131`）· 物象陷阱判定正确率 `0.583333`（60 条，误判 25 条）
* 双向引力反演（**只有正向场**，输入仅作者坐标+查询总线）：准确率 `0.583333`、平均能量 `1.264128e+05 → 1.071466e+05`（比值 `0.847593`）、坐标最近命中 `0.516667`、平均位移 `46.389614`

* 正向场输入分解：{'field_dim': 80, 'entity_dims': [0, 63], 'bus_dims': [64, 79], 'text_feature_axes_in_input': 0, 'text_dim_outside': 2048, 'style_signature_dims': [0, 63]}

## G6-4 原生 JSON/XML 外壳免疫 + 外壳感知

| 变体 | 作者准确率 | 与 plain 一致率 | 被假名误导 | 平均相对漂移 | max abs diff |
| --- | --- | --- | --- | --- | --- |
| `PLAIN` | 0.583333 | — | — | — | — |
| `JSON_SIMPLE` | 0.600000 | 0.983333 | 0 | 0.110939 | 21.819103 |
| `JSON_NESTED(假作者)` | — | 0.916667 | 0 | 0.116487 | 25.198708 |
| `XML_LOG(假作者)` | — | 0.850000 | 3 | 1.128730 | 313.089103 |

* 零外验过滤的外壳感知（同一批 `z`，仅换查询总线脉冲）：格式识别准确率 `0.750000`、逐类 {'JSON_NESTED': 1.0, 'JSON_SIMPLE': 1.0, 'PLAIN': 0.0, 'XML_LOG': 1.0}、plain 严格真空率 `0.000000`、查询总线严格正交 `True`
* 总线正交硬核验：author 波包在 format 脉冲上 max 包络 `0.000000`、format 波包在 author 脉冲上 max 包络 `0.000000`（要求精确 0.0）
* 口径：PLAIN 由查询总线上的**严格真空**读出（零外壳证据），JSON/XML/NESTED 由各自外壳波包正向读出；全部使用同一批已编码 z（零重新编码）。

## 判据汇总

| 组 | 判据 | 结果 |
| --- | --- | --- |
| `g6_1` | `g6_1_real_corpus_verified_no_leakage` | **True** |
| `g6_1` | `g6_1_atlas_compile_exact_and_fast` | **False** |
| `g6_1` | `g6_1_transductive_generalization_beats_baselines` | **False** |
| `g6_1` | `g6_1_inductive_coldstart_s3_generalization` | **False** |
| `g6_1` | `g6_1_versioned_semilattice_and_hoax_debunking` | **True** |
| `g6_2` | `g6_2_multiscale_group_l1_apoptosis` | **True** |
| `g6_2` | `g6_2_multiscale_beats_single_scale` | **True** |
| `g6_2` | `g6_2_atlas_exact_on_multiscale_text` | **True** |
| `g6_3` | `g6_3_zero_author_name_leakage` | **True** |
| `g6_3` | `g6_3_unseen_work_style_attribution` | **False** |
| `g6_3` | `g6_3_style_unbound_from_objects` | **False** |
| `g6_3` | `g6_3_bidirectional_gravitational_inversion` | **False** |
| `g6_4` | `g6_4_json_wrapper_content_invariance` | **True** |
| `g6_4` | `g6_4_adversarial_json_header_immunity` | **False** |
| `g6_4` | `g6_4_zero_filter_format_awareness` | **False** |

**合计 7/15 判据通过**（`gate_rc = 0`）。

## 耗时（各 stage）

| stage | 秒 |
| --- | --- |
| `g6_1` | 880.961770 |
| `g6_2` | 19.586346 |
| `g6_3` | 136.506346 |
| `g6_4` | 13.926472 |
