# v2.3-zeta-fix2 — 缺口 6 最终收口（4 项精准清理）实证报告

> 归档：`workspace/experiment_log/v23_zeta_fix2/`　·　驱动：`probe_v23_zeta.py --device cpu`
> 语料：`workspace/datasets/gap6_real_json/`（真实 LAMA/T-REx + ConceptNet + Wikidata zh + zh.wikisource，零合成）
> 快照：`snapshots/{v23_corpus_ops.py, probe_v23_zeta.py, fetch_gap6_corpora.py, corpus_manifest.json}`

## 1. 本轮四项修复（TO_ACT F-1…F-4）

| 修复 | 落点 | 内容 |
| :--- | :--- | :--- |
| **F-1** | `v23_corpus_ops.py::_build_candidate_pool(shell_only=True)` | 格式外壳波包**只允许 `kappa_tight = 10.5`**，移除 `kappa_loose = 5.5`。依据发现 89 的单轴真空下界 `9.7057`：`JSON_SIMPLE` 只有 1 根 `shell` 轴，配 5.5 时裸文本失配能 `Q = 5.5·sin²(π·48/256) = 1.698 < ln 20 = 2.996` ⇒ 该原子**永远不可能真空**，这正是 `PLAIN` 真空率从 0.983 掉到 0.000 的唯一原因（`v23_zeta_fix/report.json` 的真实值）。 |
| **F-1.3** | `probe_v23_zeta.py::_drift_axis_attribution` | 对外壳造成的观测漂移做**纯几何归因**：逐轴 `|Δ|` 均值 → top-3 轴 + 所属尺度区（`micro/meso/macro/bus`）+ 各区漂移质量份额。**不做任何 json/xml/re 解析或标签剥离**。 |
| **F-2.1** | `fetch_gap6_corpora.py` | ① 新增 `_relation_degree_within`：**先跨选中关系汇总**再统计 `deg_rel(e)`，`_cap_pairs` 按「`deg_rel≥3` → 跨关系复用 → 长尾」三档切片（不再每关系盲截把多属性实体切碎）；② 留出键**严格只从 `deg_rel≥3` 实体抽**；③ `_split_facts`/`slice_kg` 双重硬断言训练集 `deg_rel.min ≥ 2`。 |
| **F-2.2** | `probe_v23_zeta.py` | `g6_1_atlas_compile_exact_and_fast.detail` 补写 `target_mode / num_superposed_keys / l1_group_nominal / l1_group_calibrated / num_key_coverage_atoms / num_group_atoms`，并新增 `collapsed_u_count = num_superposed_keys − num_constraints` 与 `component_rel_errs`（逐分量 `atoms/constraints/path/rel_err`）；`report.md` 的 4 处 `None` 随之消失。 |
| **F-3.1** | `v23_corpus_ops.py::GravitationalKeyInverter` | 新增 `discriminative_feature_whitelist`：只用训练集算每条 meso/macro 特征的**布尔覆盖率** `p_a(f)`，保留 `max_a p_a − second_max ≥ 0.08`、`max_a ≥ 1.4·second`、`hits ≥ 2` 的特征白名单；`style_target_majority` / `observe` 只在该白名单上做 64D SimHash（幅度仍恒 `±48`，零词频）。`invert` 改为**确定性对称多起点**（`z0 = 0` + `dim0 ∈ {−96, −32, +32, +96}`，不看任何作者坐标），按冻结场最终势能取全局最低解，并保留单起点口径做 A/B。 |
| **F-3.2** | `fetch_gap6_corpora.py::exclusive_bigrams` | `min_ratio = 0.25` → **`min_docs = 3`（不足 8 词退 2）**：布尔存在性谓词，不再要求 25% 选段覆盖；陷阱从「每位测试作者前 10 段」改为**全部 20 段**，两位捐赠作者交替 ⇒ 6 个双向方向各 10 条。 |
| **F-4** | `.gitignore` / `copy_snapshots` | 放行 `!workspace/experiment_log/v23_zeta_fix2/`；快照新增 `corpus_manifest.json`，保证四账（`report.json` / `report.md` / `HANDOFF.md` / `学术发现.md`）可逐位核对。 |

## 2. 语料（`manifest.json`，真实、零合成）

| 项 | 数值 |
| :--- | :--- |
| KG 原始三元组 | **2995** 条 / 27 关系（T-REx 1320 + ConceptNet 800 + Wikidata zh 875） |
| 度过滤 | 2941 → 2122（丢 769 个 `deg_rel=1` 实体，760 实体） |
| 切片 | 训练 **1685** / 留出 212 行（**122 键**，多值 37）/ 冷启动 40 / 关系 25 / 实体 720 |
| 实体度 | `min 2 / median 2 / p95 4 / max 20`；**关系度 `min 2`**（F-2 断言成立） |
| 中文作者 | 鲁迅（30 页）/ 朱自清（40 页，37 单元）/ 郁达夫（29 页，23 训练作品 + 8 测试作品）；训练 180 / 测试 60 / **陷阱 60** / 名字出现 **0** |

## 3. G6-1 编译与泛化

| 量 | 数值 |
| :--- | :--- |
| 原子 / 存活 / 约束 / 唯一键 | 2480 / 2205 / **1162** / **1470** |
| `collapsed_u_count` | **308**（详见发现 109：不是切片 bug，是「内容寻址坐标」重复） |
| 分量 / 分量路径 | 25 / 全部 `dense`（`dense_cutoff = 1024`） |
| `rel_err` | **0.275698** |
| 编译耗时 | 48.5 s |
| 留出 Top-1(any-gold) / Top-3 | **0.1311** / 0.2213（122 键） |
| 版本半格（大模块 / 小模块） | 反序 **0.000e+00** / 未触及 **0.000e+00** / 回滚 **0.000e+00**（两组全 0） |


## 4. G6-2 / G6-3 实测（同一份归档的已完成阶段）

| 判据 | 结果 | 数字 |
| :--- | :--- | :--- |
| `g6_2_multiscale_group_l1_apoptosis` | ✅ | 182 原子中 87 颗**精确归零**（`apoptosis_ratio 0.478`），存活 95 |
| `g6_2_multiscale_beats_single_scale` | ✅ | 统一池 `0.5833` vs 单尺度 `micro 0.0833 / meso 0.3333 / macro 0.5` |
| `g6_2_atlas_exact_on_multiscale_text` | ✅ | `atlas_max_abs_diff 1.14e-13`、1 分量 / 127 原子 |
| `g6_3_zero_author_name_leakage` | ✅ | 训练 180 / 测试 60 / 陷阱 60、名字出现 **0**、作品互评冲突 **0** |
| `g6_3_unseen_work_style_attribution` | ❌ | `accuracy 0.5833`、鲁迅召回 `0.50`（要求 ≥0.75） |
| `g6_3_style_unbound_from_objects` | ❌ | 文风质量占比 `meso+macro 0.9939`、`micro 0.0061`；**物象陷阱 60 条（6 方向 × 10）准确率 0.5833**（要求 ≥0.70） |
| `g6_3_bidirectional_gravitational_inversion` | ❌ | `accuracy 0.5833`（单起点同为 0.5833）、`energy_ratio 0.848`（要求 <0.5）、判别性白名单 **194** 条、5 起点 |

> G6-3 三项已从「签名坍塌」（上轮 0.40）推进到 **0.5833**，但离 0.70/0.75 仍有距离；多起点与单起点
> 完全相同 ⇒ 剩余瓶颈**不是起点选择**，而是观测签名与目标签名仍不同分布（原点阱与真作者阱的势能差
> 只有 15%）。

## 5. G6-4 最终结果（单次干净完整运行，`7/15`、`gate_rc = 0`、零 Traceback）

| 判据 | 结果 | 数字 |
| :--- | :--- | :--- |
| `g6_4_json_wrapper_content_invariance` | ✅ | `JSON_SIMPLE` 与 `PLAIN` 一致率 **0.9833**、准确率 `plain 0.5833` vs `json 0.60`（`accuracy_drop −0.017`）、`mean_field_rel_drift 0.1109` |
| `g6_4_adversarial_json_header_immunity` | ❌ | `JSON_NESTED` 一致率 `0.9167`、被假作者名误导 **0/60**；`XML_LOG` 一致率 `0.85`、误导 **3/60**（`misled_ratio 0.05`）、`max_abs_diff 313.09`（vs NESTED 25.20） |
| `g6_4_zero_filter_format_awareness` | ❌ | `format_accuracy 0.75`、逐类召回 `JSON_SIMPLE 1.0 / JSON_NESTED 1.0 / XML_LOG 1.0 / **PLAIN 0.0**`、**`vacuum_ratio_plain 0.0`**、总线严格正交 `True` |

### 5.1 F-1 的规格假设**被直接证伪**（本轮最重要的负结果）

* 规格 F-1 断言：`PLAIN` 真空率 `0.0` 的唯一原因是 `JSON_SIMPLE` 的单根 `shell` 轴配了
  `kappa_loose = 5.5`（`Q = 1.698 < ln 20`），换成 `kappa_tight = 10.5` 后四类应同步 `~1.000`。
* 实测（`shell_only` 已**只**用 `kappa_tight`）：逐类召回 `JSON_SIMPLE 1.0 / JSON_NESTED 1.0 /
  XML_LOG 1.0` 全部满分，但 **`PLAIN` 仍是 `0.0`、`vacuum_ratio_plain` 仍是 `0.0`** —— 与上一轮
  未改 κ 时的数字**逐位相同**。⇒ κ_loose 既不是充分原因，也不是必要原因。
* 因此 `PLAIN` 的误激活来自**别处**（不是单轴 κ 失效）：下一轮的第一优先诊断是「在 `PLAIN` 的
  `z` 上逐原子枚举包络，找出非真空的那一颗属于哪个 `scale`/`tag`」，而不是继续调 κ。
* 同一次运行里 XML 漂移的**几何归因**（F-1.3，零剥壳）：`total_drift_mass 282.56`，
  `zone_share = {meso 0.5500, macro 0.3305, micro 0.1195, bus 0.0}`，top-3 轴为
  `micro#162 (33.75)`、`meso#1557 (33.75)`、`meso#1201 (33.75)` —— 外壳的影响集中在
  **meso 句法边界**（`<log ...>` 里的引号/尖括号/冒号改变了句法边界统计），`bus` 份额恰为 **0.0**
  证明查询总线没有被外壳污染。

## 6. 逐分量残差归因（F-2.3，`component_rel_errs`）

25 个分量全部 `path = dense`。残差呈**极端两极**：13 个分量 `rel_err ≤ 1.1e-7`（精确拟合），
其余分量 `0.20 ~ 0.81`；最差分量 `atoms 15 / constraints 31`（原子数 < 约束数 ⇒ **欠定自由度**），
`rel_err 0.810`。按发现 109，这些稠密残差分量正是「多个键共享同一 `u`」的合并行（目标不同 ⇒
最小二乘必然留残差），与求解器无关（密集 `gelsd` 与稀疏 CG 给出同一数值）。

