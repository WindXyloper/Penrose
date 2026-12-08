# HANDOFF — Penrose 交接报告

> **这份文件是跨对话的唯一真相入口。**
> 每个任务**开始前**先读它；任务**结束前**原地覆写它（8 段模板见下）。
> 规则来源：`.clinerules` 规则 14。只写事实，每个数字必须带证据路径。

**最后更新**：2026-12-08（v2.3-alpha 原理验证轮）
**当前版本**：`v2.3-alpha`（新增 `penrose_v2/v23_field_ops.py`；`sequence_trainer.py` 仍为 v2.2.4）
**HEAD commit**：以 `git log --oneline -3` 为准（本文件不自引用哈希，见 commit `65e2344` 的教训）
**一句话状态**：T2 `(m,a,b)→(a==b)^m` 在**零 BPTT / 零 Trie** 下用「1 颗 S3 指认波包」打到
**40/40（训练 24/24 + held-out 8/8 + 纯 OOV 8/8）**，关掉 S3 立刻退回 28/40；三律与隐原子凋亡 12/12 全绿；
**唯一未达成的是 TO_ACT 对 V2 Control 的两条预测**（物理上自相矛盾，已给反证与归因）。

---

## §1 状态快照

| 维度 | 现状 |
| :--- | :--- |
| 代码 | 新增 `penrose_v2/v23_field_ops.py`（3 类 + 3 工具函数）+ `probe_v23_alpha.py`；**零旧文件改动** |
| 实验 | V1-A ✅ / V1-B ✅ / V3 ✅ 全绿；V2 `pass_core=true`、`pass=false`（2 条规格预测失败，见 §4.1） |
| 门禁 | `audit_integrity_gate.py` → **rc=0 PASS**（13 个封印文件 SHA-256 + OS 只读全匹配） |
| 零回归 | Stage 1/2/4/5/6 全部 `stage_pass=true`（1.593 / 15.756 / 8.031 / 55.397 / 33.840 s） |
| 执行设备 | **本地 CPU**（远端 A100 仍不可用；`--device cpu`，未触 CUDA） |
| 已知最大缺口 | 「刚度防遗忘」未被证实（反而是**原地覆写**导致遗忘）；V1-B 未回灌 `sequence_trainer.py` |

---

## §2 本轮改动

### 2.1 新增 `penrose_v2/v23_field_ops.py`（约 790 行，零旧文件依赖改动）

* `append_wavepacket_preserving_weights`（绕过 `append_packet` 每次把 `weights` 整表清零的陷阱）、
  `smooth_torus_diff`（严格 256 周期；规格的 `sin(πΔ/256)` 版本反周期，已改 2π 版并留证）、
  `solve_group_lasso_fista`（Group-L1 + Ridge，零初始化 + 精确 Lipschitz + 动量重启，确定性）；
* `SessionWavepacketWriter`（`commit_residual` 残差律：幂等 + 同签名就地叠加；`infer_active_kappa`
  从 S1 现场继承 κ；`commit_flag_pulse` 指认脉冲可 `replace_existing`；`as_field()` 直挂真机）；
* `GeometricStiffnessElasticChain`（`K(p)=k_floor+gain·Σ clamp(1−r/R)⁴`，零频次；冻结场最小作用量松弛，
  确定性 Adam + 绕行初值探测 + int8 链输出）；
* `TwoLevelKnowledgeLedger`（挂载集 / 规范原子并集 / 稀疏凸编译 / `phi_rank` 诊断 / 自动凋亡）。

### 2.2 新增 `probe_v23_alpha.py`（约 1.3k 行，唯一实验驱动）

`python probe_v23_alpha.py --device cpu --out-dir workspace/experiment_log/v23_alpha`
（`--only {all,v1,v1a,v1b,v2,v3}`；结束自动跑 `run_all_checks()` 并把 `gate_rc` 落盘）。
与 `TO_ACT.md` 的 6 处必要偏离全部写在 `report.json → deviations`。

### 2.3 归档与文档

* 归档：`workspace/experiment_log/v23_alpha/{report.json,report.md,probe_v23_alpha.py,v23_field_ops.py,
  run_all.log,run_v1a.log,run_v1b.log,run_v2.log,run_v3.log,debug_v3_rank.py,debug_v3_rank.log}`
* `.gitignore` 增加 `!workspace/experiment_log/v23_alpha/`；`README.md` 新增 §2.8 + 边界注记；
  `学术发现.md` 追加发现 68–71。

---

## §3 已验证数字账本（全部来自真实日志）

### 3.1 V1-A：S3 残差写 + 尺度继承（真机 2 拍闭环）

| 臂 | 跨场景首轮 | 幂等跳过 | 覆写后 | 覆写后包数 | 清空复原 | S3 继承 κ |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Treatment（`inherit_kappa=True`） | **4/4** | ✅ | **4/4** | **2** | ✅ | `[12,12,12,12,0…]` |
| Control（0 维点写） | **0/4** | ✅ | 0/4 | 2 | ✅ | `[12]*16` |

证据：`workspace/experiment_log/v23_alpha/report.json → v1a`；`run_v1a.log`。

### 3.2 V1-B：Stage-7 T2 组合泛化 + 纯 OOV（真机 `tick()` 闭环）

| 项 | 结果 |
| :--- | :--- |
| 24 条训练组合 | **24/24** |
| 8 条 held-out（`S7_HELDOUT_SEQUENCES` 同口径） | **8/8**（Stage-7 v2.2.4 是 **0/8**） |
| 8 条纯 OOV `{6,7}` | **8/8** |
| 合计 | **40/40**，恒 **11 拍**，`max_idle_drift = 0.0`，零超时，正/倒序逐条一致 |
| A/B 消融（`ctx_field=None`） | **28/40**，`a==b` 的 **12/12 全错**、`a!=b` 的 28/28 全对 |
| S3 会话层波包数 | 恒 **1**（`replace_existing`） |

证据：`.../v23_alpha/report.json → v1b`、`run_v1b.log`。

### 3.3 V2：几何刚度弹性链（三臂 + 零频次审计）

| 臂 | `hub_displacement` | 步位移改变量 | 能量 前 → 后 | P1 保留 | P2 纠错 |
| :--- | :---: | :--- | :--- | :---: | :---: |
| Control（`K≡1`） | 51.981 | 6.16, 48.39, 51.98 | 16384.05 → 2792.28 | **3/3** | ✅ |
| Treatment（几何刚度） | 39.154 | 5.83, 33.99, 39.15 | 6.47e6 → 2.35e4 | **3/3** | ✅ |
| 刚性覆写（不松弛，额外诊断臂） | 0.000 | 0, 0 | — | **2/3** | ✅ |

刚度采样：`K(hub)=394.997`、`K(z1_init)=201.104`、`K(y_new)=1.104`、8 条去重锚点。
零频次审计：锚点 100× 复制乱序 ⇒ `max ΔK = 0.0`、松弛链**逐 bit 一致**。初始底座：P1 **3/3**、P2 走 `y_old`。
证据：`.../v23_alpha/report.json → v2`、`run_v2.log`。

### 3.4 V3：IO 等价三律 + 隐原子凋亡（12 条判据全绿）

| 项 | `int8` IO 一致 | 相对场误差 | 探针数 |
| :--- | :---: | :---: | :---: |
| 交换律 / 结合律 / 幂等律（含 100× 乱序复制） | ✅ / ✅ / ✅ | **0.0 / 0.0 / 0.0** | 56 |
| 擦除 B vs 独立训练 A | ✅ | 2.965e−16 | 40 |
| 擦除 A vs 独立训练 B | ✅ | 1.483e−16 | 40 |

原子权范数：擦除 B 后 `d/e/f = 47.80/39.89/35.88` 存活、`g/junk_1/junk_2 = 1e−12` 凋亡；擦除 A 完全镜像。
`rank(Φ) = 7/8`（ω≡0 原子的 sin 通道恒 0）；编译 `rel_err ≈ 3.0e−3`（λ=0.05 的收缩偏置）。
证据：`.../v23_alpha/report.json → v3`、`run_v3.log`。

### 3.5 门禁与零回归

* `audit_integrity_gate.py` → **rc = 0**（每次 `probe_v23_alpha.py` 结束自动跑并落盘 `gate_rc`）。
* Stage 1/2/4/5/6 全部 `stage_pass = true`：`1.593 / 15.756 / 8.031 / 55.397 / 33.840 s`
  （`workspace/experiment_log/v2_stage7_fix1/regression_v2_2_4/summary.json`）。
* 四组实验全跑墙钟 **4.338 s**（本地 CPU）。

---

## §4 未关闭缺口（含已证实的根因）

1. **V2 的两条规格预测失败，且原因是规格自相矛盾（已证）**
   `TO_ACT.md` 预期「Control（无刚度）`hub_displacement ≈ 0` ⇒ P1 遗忘」。实测 Control 位移 **51.98**、
   P1 **3/3**；Treatment 位移 **39.15**、P1 **3/3**（方向与预期相反）。物理归因：端点硬钉 `y_new` 后，
   最后一跳要低残差就必须把 `z2` 挪到场强 ≈ 0 的区域（离所有旧锚点 ≥ 20），这是**几何强制**，与 K 无关；
   高 K 让枢纽残差更贵，优化器反而把枢纽挪得**更少**、张力压给上游。真正的遗忘机制由**额外诊断臂**给出：
   把 `(hub → y_new)` 原地压到共享锚点 ⇒ P1 **2/3**。⇒ 要做「刚度 ↔ 遗忘」对照必须改成 **K 扫描**（§5.1）。
2. **V1-B 尚未回灌 `sequence_trainer.py`**：官方 Stage-7 门禁仍 `stage_pass=false`（T2 held-out `0/8`、
   T3 `flip_amplitude_aligned=null`）。v2.3 机制跑在原生波包层 + 真机 `tick()` 上，与 Stage-7 的 BPTT 小 RNN 是两条独立实现。
3. **V1-B 只验证了 3 字节 / 1 次比较**：4~8 字节、逐位复制等多比较场景未测；会话层「当前指认」是单包，
   多比较需要相位槽扩展（未做）。
4. **V3 的编译不是精确插值**：`rel_err 3.0e−3`（λ=0.05 收缩偏置），`int8` IO 仍逐位一致；
   若下游需要 `‖ΦW−V‖ ≈ 0` 必须做 λ 连续化（§5.4），当前未验证。
5. **版本串 `penrose_v2/__init__.py.__version__` 仍是 `2.2.2`**（封印文件，未获授权不动）。
6. **远端 A100 未复跑**：本轮全部为本地 CPU 结论。

---

## §5 下一步候选（按性价比排序）

| # | 动作 | 预期收益 | 风险 / 代价 |
| :---: | :--- | :--- | :--- |
| 1 | **V2 重做对照：K 扫描**（固定 `k_floor ∈ {1,10,100,1000}` + 几何刚度 + 原地覆写四臂） | 把「刚度 ↔ 遗忘」做成真正因果曲线（预测：K 极大 ⇒ 枢纽钉死 ⇒ P2 失败而非 P1 遗忘） | 低；只改 `probe_v23_alpha.py` 的 V2 段 |
| 2 | **把 S3 指认律回灌 `sequence_trainer.py`**（T2 held-out） | 直接推官方 Stage-7 门禁转绿 | 中高；激活文件，需重跑 Stage 5/6 零回归 |
| 3 | V1-B 扩展到 4~8 字节 / 多次比较（相位表 5~9 槽） | 证明机制可组合，不只是单元测试 | 中；需设计多相位门控表 |
| 4 | V3 的 λ 连续化（0.05 → 0.005 → 5e−4）并复核 `int8` IO | 拿到「凋亡支持 + 近精确插值」同时成立的工作点 | 低；`solve_group_lasso_fista` 已支持传参 |
| 5 | A100 复跑 V1-A/V1-B/V2/V3 | 确认 CPU 结论可迁移 | 低；等机器可用 |

---

## §6 封印与门禁状态

- 封印文件（13 个，OS 只读 + SHA-256 于 `.core_lock.json`）：
  `penrose_v2/{__init__,torus_math,manifold_store,mpu_engine,manifold_merge,elastic_trainer,bitplane_forest,
  affine_semilattice,wavepacket_layer,wavepacket_algebra}.py`、`remote_bridge.py`、`audit_integrity_gate.py`、`.clinerules`。
- **本轮零 `--unlock`、零重封印**：只新增未封印文件（`v23_field_ops.py` / `probe_v23_alpha.py`），
  `.clinerules` 与全部核心源码 SHA-256 未变（gate rc=0 即证据）。
- `v23_field_ops.py` 已自动纳入 AST 零激活 / 零计数全包扫描（`_discover_v2_modules()` 自动发现）并通过。

---

## §7 环境与常用命令

**本地**：Windows `F:\Penrose`，Python `E:\miniconda\envs\NNpython\python.exe`（CPU-only）
**远端**：`ai-pilot.Penrose` → `/home/coder/Penrose`，conda `penrose`，A100（本轮不可用）

```powershell
$PY = 'E:\miniconda\envs\NNpython\python.exe'
& $PY probe_v23_alpha.py --device cpu --out-dir workspace\experiment_log\v23_alpha   # 四组全跑 ≈ 4.4 s
& $PY probe_v23_alpha.py --device cpu --only v1b                                   # 单组
& $PY audit_integrity_gate.py                                                      # 期望 rc=0
& $PY workspace\regress_v224.py                                                    # 零回归 ≈ 115 s
```

**归档约定**：探针快照 + 完整 JSON/日志 + `report_*.md` 进 `workspace/experiment_log/<exp>/`；
新洞见追加 `学术发现.md`（本轮 68–71）；README 只保留白皮书级账本（本轮 §2.8）。

---

## §8 诚实声明

1. 本轮全部数字来自**本地 CPU** 真实运行，**没有**在 A100 上复跑；跨设备一致性未验证。
2. **V2 的 `pass=false` 是如实结果**：`TO_ACT.md` 的两条预测与能量自身的端点约束矛盾，我没有为凑绿改判据或调 K；
   `pass_core`（基线 3/3、Treatment 3/3 + P2 纠错、零频次审计）为 true。
3. **V1-B 的 40/40 不来自调参**：S3 只有 1 颗波包，载荷是硬件常量 `+64`，κ 是
   `{dim0:8, dim3:12, dims4..11:4.0}`（`8` 取自 S1 忙线门控、`4.0` 由 `2κ > ln(1/η)` 推得）。
   踩过的三个坑（多颗历史指认包 → 18/40、通配相位 → 恒匹配、m 带 Hadamard 码 → 判定失效）
   全部写进 `report.json → deviations` 与发现 69。
4. **V3 的 `d = junk_1 = 23.78` 分支是设计缺陷，已修正并留证**：干扰原子载波若落在全零维，其列与真原子
   逐 bit 相同；修正后 `rank(Φ)=7/8`、`junk = 1e−12`。证据 `debug_v3_rank.log`。
5. **未改动任何封印文件**，未 `--unlock`，未重封印；`penrose_v2/__init__.py.__version__` 仍是 `2.2.2`。
6. `probe_v23_alpha.py` 的 V1-B 用**显式逐拍循环**而非 `run_episode`（后者按单字节推进到 WFI，
   S3 写律必须落在「读完 a 之后、槽 1 拍之前」）；`tick()`、`IDLE_WFI`、真空判据全部是引擎原生逻辑。

