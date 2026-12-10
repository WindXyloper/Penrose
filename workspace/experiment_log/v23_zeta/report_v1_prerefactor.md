# Penrose v2.3-zeta 实证报告（缺口 6：真实公开语料）

* 生成时间（UTC）：`2026-12-10T14:51:37Z`
* 设备：`cpu` · torch `2.9.1+cu130` · 语料目录 `workspace\datasets\gap6_real_json`
* 真实语料清单（零合成）：`5c8aa068bcfa24313de3f7d7d5592292940e2e95ff8646f160556afeb0d9e37d`

## 语料规模（来自 manifest.json）

| 项 | 值 |
| --- | --- |
| `kg_facts_total` | 1661 |
| `kg_train_facts` | 1593 |
| `kg_transductive_tests` | 68 |
| `kg_relations` | 26 |
| `kg_train_entities` | 1049 |
| `kg_inductive_entities` | 40 |
| `author_train_segments` | 130 |
| `author_test_segments` | 40 |
| `author_object_traps` | 12 |
| `kg_sha256` | 5c8aa068bcfa24313de3f7d7d5592292940e2e95ff8646f160556afeb0d9e37d |
| `authors_sha256` | 1b4801c28def65630b3c758929a717b0bb69f263377e3af1ad1b26b72a085c04 |

## G6-1 真实公开 KG 端到端基准

* 数据：训练 1593 条 / 留出关系测试 68 条 / 冷启动实体 40 个 / 关系 26 种 / 实体 1049 个
* 图册编译：`rel_err = 0.811435`、分量 26（最大分量原子 291）、存活原子 356/931、稠密↔图册 `max_abs_diff = 5.329071e-15`、推理加速 `2.393081×`、编译 `32.157554 s`
* 留出关系 Top-1 `0.029412`（多数类基线 `0.308824`，记忆基线 `0.000000`，真空拒答率 `0.000000`）
* S3 冷启动 Top-1 `0.078431`（多数类基线 `0.039216`，查询 51 条，实体 40 个）
* 版本半格：未触及分量 `0.000000` / 卸载回滚 `0.000000` / 反序交换律 `48.023933`
* 辟谣：伪包跨图残差 `0.000000` vs 正交真领域 `0.000000` ⇒ 分离比 `0.000000`（误杀=False）

### 逐关系留出准确率

| 关系 | 测试数 | Top-1 |
| --- | --- | --- |
| `ConceptNet/AtLocation` | 1 | 0.000000 |
| `ConceptNet/CapableOf` | 2 | 0.000000 |
| `ConceptNet/ReceivesAction` | 1 | 0.000000 |
| `ConceptNet/UsedFor` | 1 | 0.000000 |
| `T-REx/field of work` | 1 | 0.000000 |
| `T-REx/genre` | 1 | 0.000000 |
| `T-REx/instrument` | 1 | 0.000000 |
| `T-REx/position held` | 1 | 1.000000 |
| `T-REx/work location` | 3 | 0.333333 |
| `http://www.wikidata.org/prop/direct/P30` | 20 | 0.000000 |
| `http://www.wikidata.org/prop/direct/P36` | 11 | 0.000000 |
| `http://www.wikidata.org/prop/direct/P37` | 23 | 0.000000 |
| `http://www.wikidata.org/prop/direct/P47` | 2 | 0.000000 |

## G6-2 多尺度特征捕捉器（尺度消融）

| arm | 尺度 | 测试准确率 | 候选原子 | 精确凋亡 | 凋亡率 | 存活 | rel_err | 图册 max_abs_diff | 耗时 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `micro_only` | micro | 0.400000 | 37 | 0 | 0.000000 | 37 | 0.679012 | 0.000000 | 6.310017 |
| `meso_only` | meso | 0.000000 | 0 | 0 | 0.000000 | 0 | 1.000000 | 0.000000 | 3.322321 |
| `macro_only` | macro | 0.075000 | 12 | 11 | 0.916667 | 1 | 0.995360 | 0.000000 | 3.759704 |
| `all_scales_unified` | micro,meso,macro | 0.450000 | 49 | 10 | 0.204082 | 39 | 0.660181 | 1.421085e-14 | 6.114217 |

## G6-3 「鲁迅的文章是鲁迅写的」

* 零泄露：作者名出现 `0` 次 / 跨作品重叠违规 `0` 次 / 训练 130 段 / 测试 40 段 / 物象陷阱 12 条
* 跨作品未见选段归属准确率 `0.450000`（鲁讯召回 `0.550000`，随机基线 `0.333333`）逐类召回 {'朱自清': 0.35, '鲁迅': 0.55}
* 文风/物象解耦：`meso+macro` 锁定质量占比 `0.000000`（micro `0.000000`）· 物象陷阱判定正确率 `0.333333`（12 条，误判 8 条）
* 双向引力反演（**只有正向场**，输入仅作者坐标+查询总线）：准确率 `0.000000`、平均能量 `73728.000000 → 0.053199`（比值 `7.215526e-07`）、坐标最近命中 `0.000000`、平均位移 `41.112146`

* 正向场输入分解：{'field_dim': 48, 'entity_dims': [0, 31], 'bus_dims': [32, 47], 'text_feature_axes_in_input': 0, 'text_dim_outside': 1024, 'style_signature_dims': [0, 31]}

## G6-4 原生 JSON/XML 外壳免疫 + 外壳感知

| 变体 | 作者准确率 | 与 plain 一致率 | 被假名误导 | 平均相对漂移 | max abs diff |
| --- | --- | --- | --- | --- | --- |
| `PLAIN` | 0.500000 | — | — | — | — |
| `JSON_SIMPLE` | 0.475000 | 0.950000 | 0 | 1.012741e+12 | 17.369811 |
| `JSON_NESTED(假作者)` | — | 0.625000 | 1 | 5.669863e+12 | 60.800750 |
| `XML_LOG(假作者)` | — | 0.525000 | 5 | 1.045925e+13 | 56.432249 |

* 零外验过滤的外壳感知（同一批 `z`，仅换查询总线脉冲）：格式识别准确率 `0.631250`、逐类 {'JSON_NESTED': 0.975, 'JSON_SIMPLE': 0.45, 'PLAIN': 0.1, 'XML_LOG': 1.0}、plain 严格真空率 `0.100000`
* 口径：PLAIN 由查询总线上的**严格真空**读出（零外壳证据），JSON/XML/NESTED 由各自外壳波包正向读出；全部使用同一批已编码 z（零重新编码）。

## 判据汇总

| 组 | 判据 | 结果 |
| --- | --- | --- |
| `g6_1` | `g6_1_real_corpus_verified_no_leakage` | **True** |
| `g6_1` | `g6_1_atlas_compile_exact_and_fast` | **False** |
| `g6_1` | `g6_1_transductive_generalization_beats_baselines` | **False** |
| `g6_1` | `g6_1_inductive_coldstart_s3_generalization` | **False** |
| `g6_1` | `g6_1_versioned_semilattice_and_hoax_debunking` | **False** |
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

**合计 6/15 判据通过**（`gate_rc = 0`）。

## 耗时（各 stage）

| stage | 秒 |
| --- | --- |
| `g6_1` | 110.524755 |
| `g6_2` | 19.793676 |
| `g6_3` | 22.235389 |
| `g6_4` | 13.628459 |
