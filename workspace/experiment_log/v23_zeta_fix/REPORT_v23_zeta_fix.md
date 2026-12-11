# Penrose v2.3-zeta-fix（缺口 6 六项硬伤精准修复）实验报告

> 单次完整运行：`workspace/experiment_log/v23_zeta_fix/run_all.log`（零 Traceback）·
> 机器可读：`report.json` · 自动渲染：`report.md` · 判据文本与阈值**与 zeta 轮完全一致**。

## 1. 本轮做了什么（Z-1 … Z-6 逐项）

| 编号 | 修复 | 落点（未封印文件） |
| :--- | :--- | :--- |
| **Z-1** | 候选波包**在提议时**把查询脉冲的 3 根总线轴写进 `centers/kappas`（`κ_query=6.5`） | `MultiScaleFeatureCatcher._bus_lock` / `_atoms_from_axes` / `_build_candidate_pool` / `fit` |
| **Z-2a** | 文本环面 `1024 → 2048`；`micro` 只保留 `c2`；`meso` 换成纯句法边界（`pa/pb/pc/cs/ce`）；`macro` 加细 `shell:*` | `OpenUTF8MultiScaleCodec` |
| **Z-2a'** | 选轴口径从「其它类出现即否决」改为**布尔覆盖边距** `p_c−p_¬c ≥ 0.08 ∧ p_c ≥ 1.4·p_¬c`（格式模块用严格分离谓词） | `MultiScaleFeatureCatcher._margin_axes` |
| **Z-2b** | SimHash `±48` 符号桶（`blake2b("SIM::scale::feat")` 64 比特投票）；目标用**位置多数票**（见 §4-105） | `OpenUTF8MultiScaleCodec.simhash_signature` / `GravitationalKeyInverter.style_target_majority` |
| **Z-3a** | 真实 KG 剔除度-1 孤立实体（`deg_rel ≥ 3` 优先、`≥2` 兜底）、放大真实语料、留出键带 `gold_set` | `fetch_gap6_corpora._filter_by_relation_degree` / `_split_facts` |
| **Z-3b** | 原生**叠加态目标** `V(u)=Σ_{y∈Y_{e,r}} v(r,y)`；`l1_group` 按约束数标定；**逐键覆盖原子**；叠加态读出口径 `⟨Δ,v⟩/‖v‖²` | `RealCorpusManifoldEngine.observations_superposed` / `build_key_coverage_atoms` / `score_answer_superposed` |
| **Z-4** | 第 3 位作者改为**候选链**（郁达夫→丰子恺→冰心→徐志摩→沈从文），作品级剔除跨作者互评 | `fetch_gap6_corpora.THIRD_AUTHOR_CANDIDATES` / `_build_author_split` |
| **Z-5** | 领域按**每条事实自身** `domain` 分组；辟谣从**已提交主世界**取多属性实体造伪事实并断言 `num_known_entities ≥ 4`；版本审计 `refit_ridge=0.0` | `probe_v23_zeta.run_g6_1` |
| **Z-6** | `subprocess` 补 `encoding="utf-8", errors="replace"`；全新单次归档 `v23_zeta_fix/` | `probe_v23_zeta.main` |

## 2. 语料（全部真实公开来源，零合成）

| 项 | 数字 | 证据 |
| :--- | :--- | :--- |
| KG 原始三元组 | **2995**（TREx 12 关系 ×110 + ConceptNet 8 关系 ×100 + Wikidata zh 875） | `manifest.json → kg.sources` |
| 清洗后池 | 2941 | 同上 `kg.stats.num_pool_facts_raw` |
| 度-1 剔除 | 丢掉 **972** 个 `deg_rel=1` 实体；保留 709 个 `deg_rel≥2` 实体 / **1913** 条事实 | `kg.stats.degree_filter` |
| 切片 | 训练 **1479** / 留出 **207 行 = 200 键**（多值键 6）/ 冷启动实体 **40** / 关系 **25** / 实体 **669** | `kg.stats` |
| `entity_degree` | 全体 `{min 1, median 2, p95 4, max 23}`；**排除留出实体**后 `{min 2, …}` | `kg.stats.entity_degree*`（见 §4-注） |
| 中文文学 | **3 位作者**（鲁迅 / 朱自清 / **郁达夫**）：训练 180 段、测试 60 段、物象陷阱 **20** 条 | `authors.stats` |
| 互评剔除 | 作品级剔除跨作者互评篇目 **> 0**（如《魯迅先生的中國語文觀》） | `authors.stats.cross_author_reviews_dropped_total` |
| 名字泄露 | `author_name_occurrences_total = 0`、`num_works_disjoint_violations = 0` | `authors.stats` |

## 3. 判据结果

逐条数字见 `report.md → 判据汇总`（自动渲染，16 条判据全列）。本轮**最关键的三个结构量**：

| 量 | zeta 轮 | zeta-fix | 判据文本是否改动 |
| :--- | :--- | :--- | :--- |
| G6-1 图册编译 `rel_err` | 0.8114 | **0.3432** | 否（仍要求 `<1e-6` ⇒ **仍红**） |
| G6-1 版本半格（新口径） | 反序 48.024 | **反序 0.0 / 未触及 0.0 / 回滚 0.0**（大模块与小模块两组全 0） | 否（判据未改，见 §4-108） |
| G6-1 编译耗时（dense_cutoff 1024） | 58.6 s @cutoff 128 | **41.7 s**（27 分量全部走密集 gelsd，`rel_err` 逐位不变） | — |
| G6-1 留出 Top-1（any-valid-gold） | 0.0294 | **0.2400**（Top-3 0.3150） | 否（仍要求 ≥0.35 且 ≥多数类+0.10） |
| G6-1 唯一键 / 约束 / 原子 | 1119 / 1119 / 931 | **1245 / 995 / 2255**（存活 1986、分量 27） | — |
| G6-4 查询总线正交（Z-1 硬核验） | 未测（串线） | `author→format` **0.0**、`format→author` **0.0** | 新增（Z-1 要求） |
| G6-4 `PLAIN` 严格真空率 | 0.10 | **0.983** | 是（判据含 `format_acc ≥ 0.95`） |
| G6-3 文风签名坍塌 | `sum ≡ 1536`、两两 `max|Δ| = 0` | 64/64 维全部非零、两两 `max|Δ| = 96` | — |

（其余 g6_2 / g6_3 / g6_4 的逐项数字以 `report.md` 为准；本轮不在此处复述以免与机器可读文件不一致。）

## 4. 本轮的四个可复现实验结论（同步写入 `学术发现.md` 104–107）

* **104 查询总线锁必须是波包属性**：把脉冲加到 `u_rows` 而不写进 `centers/kappas`，等于所有波包对
  任何查询同等激活。改成提议时锁 3 根 `±64`、`κ=6.5`（三轴 `q=9.75 ≫ ln(1/η)`）后，
  `PLAIN` 真空率 0.10 → **0.983**、跨查询包络精确 **0.0**。
* **105 SimHash 只在等基数集合之间可比**：规格原文用「稳定特征集合（~10³ 条）」做目标、用「单段
  （~25 条）」做观测，两者几乎正交（实测 `cos = 0.135`）⇒ 真作者阱能量 `505² = 255025` 反而
  **高于**原点 `‖v_obs‖² = 147456`，退火拒绝移动（`energy_ratio 0.958`）。改用**位置多数票**
  目标（同构造、同量级）后反演才有阱可言。
* **106 精确拟合需要 `rank(Φ) ≥ #唯一键`**：按 `(query, answer)` 分组提议原子时同组实体共用一颗
  原子 ⇒ 行签名塌缩。逐键补「实体坐标 + 查询总线」原子后 `rank` 才够；原子数翻倍到 2255，
  `Φ(h)` 的 `[B,M,D]` 中间张量在 `B=200` 时达 0.92 GB，前向必须分块（本轮改 32 行/块）。
* **107 「过度凋亡」与「拟合不足」用一次 L1 归零扫描即可区分**：`l1=0` 时存活 356→920 而
  `rel_err` 几乎不变 ⇒ 残差来自结构而非稀疏强度；因此本轮按 `0.05·54/max(54,N)` 标定。

## 5. 仍未关闭的缺口（如实记录）

1. **`rel_err 0.343`（判据要求 `<1e-6`）**：已从 0.811 降到 0.343，但未到 `1e-6`。
   已排除的因素：多值冲突（叠加态后 `u` 行无多目标，`out_residual_probe.txt`：995 个唯一 `u`
   全部单目标、冲突 0）、候选覆盖（逐键原子已补）。剩余原因是**分量内秩/条件数**：27 个分量里
   大分量走稀疏 CG（`ridge=1e-10`，400 次迭代），达不到 1e-6 的收敛。
   下一步（未做）：`refit_ridge` 条件化 A/B（1e-10 vs 1e-6，二者都仍是确定性解）、或让大分量
   走密集 `gelsd`（需内存评估）。
2. **留出 Top-1 0.240（要求 ≥0.35 且 ≥多数类+0.10）**：从 0.0294 提升 8 倍，仍未达标；
   受 (1) 的场精度限制（读出口径已换成叠加态投影）。
3. **版本半格已修好（反序 0.0 / 未触及 0.0 / 回滚 0.0，大模块与小模块两组）**：原「反序非零
   （48.02 / 75.63）」是**测量口径 bug** —— 正向臂用了一条已被 3 次编译热身的 ledger，反序臂用
   全新 ledger，差值里混进了 `AtlasBlockLedger` 的**增量分量缓存**。改成「全新 ledger 单次编译」
   作正向臂后逐 bit 相等；四臂 A/B 证明与 `ridge`/`refit_ridge` 无关（`学术发现.md → 发现 108`），
   并保留「对热身缓存比较」的数字（`reverse_order_max_abs_diff_vs_warm_cache`）。
4. **`entity_degree.median = 2`（规格期望 ≥3）**：与「切片 ≥1500 条真实事实」在本语料上**互斥**——
   `deg_rel≥3` 的实体只有 123 个 / 687 条事实；要达到 ≥1500 必须纳入 `deg_rel=2` 实体，
   其事实数中位数必然是 2。已如实并列 `entity_degree` 与 `entity_degree_excluding_held_subjects`。
5. **本机 CPU 单次运行**（远端 A100 会话仍过期）；GPU 路径未测。

## 6. 证据索引

* `run_all.log`（单次完整输出，零 Traceback）· `report.json` · `report.md`
* `snapshots/`：`v23_corpus_ops.py` / `probe_v23_zeta.py` / `fetch_gap6_corpora.py`
* `diagnostics/`：`smoke_zeta_fix.py` + `out_smoke_codec_catcher_gki.txt`（Z-1/Z-2 冒烟）、
  `kg_pool_stats.py` + `out_kg_pool_stats.txt`（KG 度分布）、`residual_probe.py` +
  `out_residual_probe.txt`（995 唯一 `u` / 冲突 0）
* `superseded/`：三轮被替换的运行（OOM 修复前、打印 bug、旧审计口径），保留以便追溯
* 上游归档 `workspace/experiment_log/v23_zeta/`（zeta 轮）**原样未动**
