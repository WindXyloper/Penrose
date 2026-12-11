# Penrose v2.3-zeta 实证报告（缺口 6：真实公开语料）

* 生成时间（UTC）：`2026-12-10T23:37:17Z`
* 设备：`cpu` · torch `2.9.1+cu130` · 语料目录 `workspace\datasets\gap6_real_json`
* 真实语料清单（零合成）：`1fee0454f8b9cee174b25cacfc6ef416149ae832661b1304bd75e504ab9eb46c`

## 语料规模（来自 manifest.json）

| 项 | 值 |
| --- | --- |
| `kg_facts_total` | 1686 |
| `kg_train_facts` | 1479 |
| `kg_transductive_tests` | 207 |
| `kg_relations` | 25 |
| `kg_train_entities` | 669 |
| `kg_inductive_entities` | 40 |
| `author_train_segments` | 180 |
| `author_test_segments` | 60 |
| `author_object_traps` | 20 |
| `kg_sha256` | 1fee0454f8b9cee174b25cacfc6ef416149ae832661b1304bd75e504ab9eb46c |
| `authors_sha256` | b381cb5a79ec2bb2b60cb5748fc8c4b8f7531f10596182c7066f9a1f0e647d4c |

## G6-1 真实公开 KG 端到端基准

* 数据：训练 None 条 / 留出关系测试 None 条 / 冷启动实体 None 个 / 关系 None 种 / 实体 None 个
* 图册编译：`rel_err = None`、分量 None（最大分量原子 None）、存活原子 None/None、稠密↔图册 `max_abs_diff = None`、推理加速 `None×`、编译 `None s`
* 叠加态目标 / L1 标定 / 逐键覆盖原子：目标口径 `None`、约束 None 条（唯一键 None）、`l1_group` None → None、覆盖原子 None 颗
* 留出关系 Top-1 `None`（多数类基线 `None`，记忆基线 `None`，真空拒答率 `None`）
* 叠加态多值口径：Top-1 (any-valid-gold) `None` / Top-1 (strict-single-gold) `None` / Top-3 (any-valid) `None` / MRR `None` / 留出键 None 个（多值 None，单值 None）
* S3 冷启动 Top-1 `None`（多数类基线 `None`，查询 None 条，实体 None 个）
* 版本半格：未触及分量 `None` / 卸载回滚 `None` / 反序交换律 `None`
* 辟谣：伪包跨图残差 `None` vs 正交真领域 `None` ⇒ 分离比 `None`（误杀=None）

### 逐关系留出准确率

| 关系 | 测试数 | Top-1 |
| --- | --- | --- |

## G6-2 多尺度特征捕捉器（尺度消融）

| arm | 尺度 | 测试准确率 | 候选原子 | 精确凋亡 | 凋亡率 | 存活 | rel_err | 图册 max_abs_diff | 耗时 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `micro_only` | micro | 0.083333 | 16 | 0 | 0.000000 | 16 | 0.930759 | 0.000000 | 2.348667 |
| `meso_only` | meso | 0.333333 | 70 | 58 | 0.828571 | 12 | 0.818707 | 1.421085e-14 | 4.033402 |
| `macro_only` | macro | 0.350000 | 28 | 8 | 0.285714 | 20 | 0.793516 | 3.552714e-15 | 3.782110 |
| `all_scales_unified` | micro,meso,macro | 0.500000 | 180 | 102 | 0.566667 | 78 | 0.561602 | 7.105427e-15 | 8.066234 |

## G6-3 「鲁迅的文章是鲁迅写的」

* 零泄露：作者名出现 `0` 次 / 跨作品重叠违规 `0` 次 / 训练 180 段 / 测试 60 段 / 物象陷阱 20 条
* 跨作品未见选段归属准确率 `0.500000`（鲁讯召回 `0.500000`，随机基线 `0.333333`）逐类召回 {'朱自清': 0.6, '郁达夫': 0.4, '鲁迅': 0.5}
* 文风/物象解耦：`meso+macro` 锁定质量占比 `0.893026`（micro `0.106974`）· 物象陷阱判定正确率 `0.450000`（20 条，误判 11 条）
* 双向引力反演（**只有正向场**，输入仅作者坐标+查询总线）：准确率 `0.366667`、平均能量 `1.424640e+05 → 1.364391e+05`（比值 `0.957709`）、坐标最近命中 `0.383333`、平均位移 `46.747053`

* 正向场输入分解：{'field_dim': 80, 'entity_dims': [0, 63], 'bus_dims': [64, 79], 'text_feature_axes_in_input': 0, 'text_dim_outside': 2048, 'style_signature_dims': [0, 63]}

## G6-4 原生 JSON/XML 外壳免疫 + 外壳感知

| 变体 | 作者准确率 | 与 plain 一致率 | 被假名误导 | 平均相对漂移 | max abs diff |
| --- | --- | --- | --- | --- | --- |
| `PLAIN` | 0.483333 | — | — | — | — |
| `JSON_SIMPLE` | 0.416667 | 0.916667 | 0 | 15.916430 | 42.421112 |
| `JSON_NESTED(假作者)` | — | 0.983333 | 0 | 2.602135 | 11.456949 |
| `XML_LOG(假作者)` | — | 0.800000 | 3 | 169.932327 | 410.466247 |

* 零外验过滤的外壳感知（同一批 `z`，仅换查询总线脉冲）：格式识别准确率 `0.750000`、逐类 {'JSON_NESTED': 1.0, 'JSON_SIMPLE': 0.016666666666666666, 'PLAIN': 0.9833333333333333, 'XML_LOG': 1.0}、plain 严格真空率 `0.983333`、查询总线严格正交 `True`
* 总线正交硬核验：author 波包在 format 脉冲上 max 包络 `0.000000`、format 波包在 author 脉冲上 max 包络 `0.000000`（要求精确 0.0）
* 口径：PLAIN 由查询总线上的**严格真空**读出（零外壳证据），JSON/XML/NESTED 由各自外壳波包正向读出；全部使用同一批已编码 z（零重新编码）。

## 判据汇总

| 组 | 判据 | 结果 |
| --- | --- | --- |
| `g6_2` | `g6_2_multiscale_group_l1_apoptosis` | **True** |
| `g6_2` | `g6_2_multiscale_beats_single_scale` | **True** |
| `g6_2` | `g6_2_atlas_exact_on_multiscale_text` | **True** |
| `g6_3` | `g6_3_zero_author_name_leakage` | **True** |
| `g6_3` | `g6_3_unseen_work_style_attribution` | **False** |
| `g6_3` | `g6_3_style_unbound_from_objects` | **False** |
| `g6_3` | `g6_3_bidirectional_gravitational_inversion` | **False** |
| `g6_4` | `g6_4_json_wrapper_content_invariance` | **False** |
| `g6_4` | `g6_4_adversarial_json_header_immunity` | **False** |
| `g6_4` | `g6_4_zero_filter_format_awareness` | **False** |

**合计 4/10 判据通过**（`gate_rc = 0`）。

## 耗时（各 stage）

| stage | 秒 |
| --- | --- |
| `g6_1` | None |
| `g6_2` | 18.582373 |
| `g6_3` | 29.070213 |
| `g6_4` | 14.480174 |
