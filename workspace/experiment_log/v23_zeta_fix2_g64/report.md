# Penrose v2.3-zeta 实证报告（缺口 6：真实公开语料）

* 生成时间（UTC）：`2026-12-11T09:03:44Z`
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

## G6-4 原生 JSON/XML 外壳免疫 + 外壳感知

| 变体 | 作者准确率 | 与 plain 一致率 | 被假名误导 | 平均相对漂移 | max abs diff |
| --- | --- | --- | --- | --- | --- |
| `PLAIN` | 0.583333 | — | — | — | — |
| `JSON_SIMPLE` | 0.600000 | 0.983333 | 0 | 0.110939 | 21.819103 |
| `JSON_NESTED(假作者)` | — | 0.916667 | 0 | 0.116487 | 25.198708 |
| `XML_LOG(假作者)` | — | 0.850000 | 3 | 1.128730 | 313.089103 |

* 零外验过滤的外壳感知（同一批 `z`，仅换查询总线脉冲）：格式识别准确率 `1.000000`、逐类 {'JSON_NESTED': 1.0, 'JSON_SIMPLE': 1.0, 'PLAIN': 1.0, 'XML_LOG': 1.0}、plain 严格真空率 `1.000000`、查询总线严格正交 `True`
* 总线正交硬核验：author 波包在 format 脉冲上 max 包络 `0.000000`、format 波包在 author 脉冲上 max 包络 `0.000000`（要求精确 0.0）
* 口径：PLAIN 由查询总线上的**严格真空**读出（零外壳证据），JSON/XML/NESTED 由各自外壳波包正向读出；全部使用同一批已编码 z（零重新编码）。

## 判据汇总

| 组 | 判据 | 结果 |
| --- | --- | --- |
| `g6_4` | `g6_4_json_wrapper_content_invariance` | **True** |
| `g6_4` | `g6_4_adversarial_json_header_immunity` | **False** |
| `g6_4` | `g6_4_zero_filter_format_awareness` | **True** |

**合计 2/3 判据通过**（`gate_rc = 0`）。

## 耗时（各 stage）

| stage | 秒 |
| --- | --- |
| `g6_1` | None |
| `g6_2` | None |
| `g6_3` | None |
| `g6_4` | 16.871371 |
