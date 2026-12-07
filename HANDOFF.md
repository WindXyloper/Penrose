# HANDOFF — Penrose 交接报告

> **这份文件是跨对话的唯一真相入口。**
> 每个任务**开始前**先读它；任务**结束前**原地覆写它（8 段模板见下）。
> 规则来源：`.clinerules` 规则 14。只写事实，每个数字必须带证据路径。

**最后更新**：2026-12-07（工作流改造轮）
**当前版本**：`v2.2.4`（架构与行为；`penrose_v2/__init__.py.__version__` 仍为 `2.2.2`，见 §6）
**HEAD commit**：以 `git log --oneline -3` 为准；本文件补记时 HEAD 为 `e1cf215`（`docs(handoff): 补记工作流改造轮`）
**本轮两个关键 commit**：`5bbc7b9` 工作流改造（.clinerules + 规则 14 + 本文件）→ `5da5f71` v2.2.4 代码修复
**一句话状态**：Stage-7 的真机死锁已根除（T1 6/6、T3 3/3、B4 32/32），门禁仍 `stage_pass=false`，卡在 **T2 组合泛化**（held-out 0/8）与 **T3 微扰测量口径**两件事上。

---

## §1 状态快照（读到这里就该知道现在在哪）

| 维度 | 现状 |
| :--- | :--- |
| 代码 | `penrose_v2/sequence_trainer.py` = v2.2.4（bus-reset 初值 + 严格读拍 + legacy `ready`） |
| 阶段验收 | Stage 1/2/3/4/5/6 全绿；Stage 7 **部分通过**（`stage_pass=false`） |
| 门禁 | `audit_integrity_gate.py` → rc=0 PASS（13 个封印文件 SHA-256 全匹配） |
| 工作树 | 干净（0 未提交变更） |
| 执行设备 | **本地 CPU**（远端 A100 本轮不可用，所有数字为 `--device cpu`） |
| 已知最大缺口 | T2 零 Trie 组合泛化 0/8 + T3 微扰不可翻转 |

---

## §2 本轮改动

### 2.1 v2.2.4 代码修复（commit `5da5f71`）

**唯一改的动力文件**：`penrose_v2/sequence_trainer.py`（+173 行）

1. `_init_layer` 新增**硬件总线复位初值**：把三行硬件常量写进 `ω≡0` 常数波包 ——
   计算区 `dim0 = -BUSY_LEVEL(-64)`、归位区 `dim1 = -level(y)`。
   因包络 `env=(max(exp(-q)-η,0)/(1-η))²` 在 η 外**严格为 0**，三行只在本区中心生效 ⇒
   `step 0` 即精确满足 `F(就绪)≡0`、`F(忙态)=(-64,0)`、`F(发射态)=(0,-level)`。
   实测 `step 0`：`pin=1627.8081`、`ready=0.0000`、`still=0.000000`。
2. `ready` 回退为 `Σ/(2·batch·slots)`。`0.5(mean+max)` 把最坏发射槽的回拉系数
   从 `5/36=0.139` 放大到 `2.5`（18 倍），超过 `L_pin` 的 ~1/12，把 `e₁` 锁死在归位波包真空里（T1 `6/6 → 0/6`）。
3. 读拍保持严格物理口径 `s = h ⊕ round(e(x_k))`（不含 `F(h)`）；`still` 保持 int8 死区 hinge；
   `simulate_sequence` 与 `run_episode` / 真机 `IDLE_WFI` 逐拍同口径，docstring 同步。

**为什么不靠加大 `still_weight`**：C1 对照（零初值 + `still` 升温课程）拿到 T1 `6/6` 但 T3 `0/3`、B4 `16/32`，
死锁劈裂原样不动 ⇒ **初始条件比惩罚强度重要一个数量级**（发现 67）。

### 2.2 工作流改造（commit `5bbc7b9`，无源码改动）

用户授权：**不再依赖 Plan Mode**，由 Act Mode 全流程自治；任务首尾各有一份交接报告。

- `.clinerules` 规则 13 重写：`Plan-Mode-Only Source Changes` → `Act-Mode Autonomous Execution & Honest Evidence`。
  Plan Mode 变为可选、永不作闸门；保留反奖励黑客红线（禁造魔数/禁改判据/禁改封印文件/禁报无日志支撑的指标）、
  hypothesis-first A/B（一次只改一个因果变量并归档）、small reversible steps（可能使已验证阶段失效的改动必须重跑零回归）。
- `.clinerules` 新增**规则 14：Handoff Report Protocol** —— 任务开始先读本文件并用真实文件/日志复核，
  结束前原地覆写 8 段模板，只写事实、每个数字带证据路径、`<=160` 行。
- `.clinerules` 规则 9/12：封印文件变更改为官方协议 `--unlock --reason` → edit →
  `--seal --rotate --reason` → 确认 rc=0；**`.clinerules` 自身同样受此约束**。
- `.clinerules` 末段 `DUAL-MODEL DIVISION OF LABOR` → `EXECUTION MODEL (single-mode)`：
  深度推理写进本文件 §4/§5 与 `experiment_log/<exp>/report_*.md`，不另开会话。

---

## §3 已验证数字账本（全部来自真实日志，可直接复查）

### 3.1 三组变体对照（本地 CPU，1600+400 步，真机闭环）

| 变体 | 初值 | 读拍 | T1 | T3 | B4 全语料 | T2 held-out |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| v2.2.3 / G0 | 零 | 含 `F(h)` | 6/6 | 0/3 | 16/32（`m=0` 全死锁） | 2/8 |
| C1（`still` 升温课程） | 零 | 含 `F(h)` | 6/6 | **0/3** | **16/32** | 0/8 |
| **C2（采用）** | **bus-reset** | **无 `F(h)`** | **6/6** | **3/3** | **32/32** | 0/8 |
| C3（对照） | bus-reset | 含 `F(h)` | 6/6 | 3/3 | 32/32 | 0/8 |

C2 ≡ C3 ⇒ 修好初值后"白嫖 `F(h)`"通道自动失效，故取物理更纯的 C2。
证据：`workspace/experiment_log/v2_stage7_fix1/report_c{1,2,3}_{t1t3,b4t2}.json` 与同名 `.log`。

### 3.2 官方 Stage-7 门禁（`python test_remote.py --stage 7`，本地 CPU）

| 项 | 结果 | 明细 |
| :--- | :---: | :--- |
| T1 时序破缺 | ✅ true | `6/6`，`got=[[1],[2],[0],[2],[0],[1]]`，step 1999 `loss` 严格 0 |
| T2 组合泛化 | ❌ false | train `24/24`、frames `24/24`，**held-out `0/8`** |
| T3 上下文分叉 | ❌ false | 行为全对：`ctx_a→[0,0]`、`ctx_b→[1,1]`、`bare→[0,0]`、`max_ready_step_residual=0.0`；但 `flip_amplitude_aligned=null`，`prefix_separation_norm=250.6252` |
| T4 零频次/零顺序 | ✅ true | `max_param_delta=0.0`（逐 bit 一致），门禁 `rc=0` |
| 总 | `stage_pass=false` | `wall_seconds=146.02` |

证据：`workspace/experiment_log/v2_stage7_fix1/stage7/report.json` + `stage7_full_cpu.log`。

### 3.3 零回归（v2.2.4 落地后重跑）

Stage 1/2/4/5/6 全部 `stage_pass=true`，`1.43 / 14.63 / 7.74 / 42.08 / 33.15 s`。
证据：`workspace/experiment_log/v2_stage7_fix1/regression_v2_2_4/summary.json`。

---

## §4 未关闭缺口（含已证实的根因，不要重复踩）

1. **T2 组合泛化 = 0/8（最高优先级）**
   训练 `loss` 精确归零、train `24/24`，但 held-out `0/8` ⇒ **纯记忆化**。
   已排除：几何 bug（T1/B4/T3 行为全对）、调参问题（`still_weight` 加大反而更差）。
   方向：零频次/零顺序约束下的归纳偏置 —— 降低 `num_compute` 让多槽共享同一算子、
   载波表按几何邻近重排（不引入计数）、对 `e(x)` 载波编码加平滑先验。
   **禁止**用"多训练几轮"或"改判据"来凑绿。
2. **T3 微扰不可翻转（测量口径问题，不是解错）**
   两盆在 256 环面上相距 `250.63`（近乎对跖），`amp ∈ {1..48}` 沿 28 根自由轴全部不翻盆
   （`axis_flip_count=0`）。吸引盆**过深**而非过浅。
   方向：把注入点从"就绪态直接加位移"改到"计算拍前的载波输入"，或把幅度上界调到与盆地直径同量级；
   测量协议必须在 `report_*.md` 里写清"注入量纲"。
3. **版本串 2.2.2**：`penrose_v2/__init__.py` 属封印集，未获授权不动（铁律 12）。
4. **远端 A100 未复跑**：本轮全部为本地 CPU 结论，A100 恢复后需原样复跑 Stage-7 确认同一结论。

---

## §5 下一步候选（按性价比排序）

| # | 动作 | 预期收益 | 风险 / 代价 |
| :---: | :--- | :--- | :--- |
| 1 | 先做一次 T3 微扰**测量口径**改造（只改探针，不改核心） | 可能让 T3 直接转绿 | 低；只碰 `probe_*.py` |
| 2 | T2 归纳偏置实验：`num_compute` 4→2 与载波表几何重排做 A/B | 揭示记忆化是否由"每槽独立算子"导致 | 中；需重跑 Stage-5 回归 |
| 3 | A100 复跑 Stage-7 全量 | 确认 CPU 结论可迁移 | 低；等机器可用 |
| 4 | 申请解锁 `penrose_v2/__init__.py` 把版本串推到 `2.2.4` | 版本号与实现对齐 | 需用户授权 |

---

## §6 封印与门禁状态

- 封印文件（13 个，OS 只读 + SHA-256 记录于 `.core_lock.json`）：
  `penrose_v2/{__init__,torus_math,manifold_store,mpu_engine,manifold_merge,elastic_trainer,bitplane_forest,affine_semilattice,wavepacket_layer,wavepacket_algebra}.py`、
  `remote_bridge.py`、`audit_integrity_gate.py`、`.clinerules`。
- **修改封印文件的唯一合法路径**：`audit_integrity_gate.py --unlock --reason "<why>"` → 编辑 →
  `audit_integrity_gate.py --seal --rotate --reason "<why>"` → 确认 rc=0。
- 2026-12-07 已按该路径重写 `.clinerules`（Plan→Act 自治 + 本交接协议）：
  SHA-256 `1d9149ab59f6… → 1af2dac8bd69…`，`sealed_at_utc = 2026-12-07T14:00:23Z`，
  重封印原因已写入 `workspace/core_modification_audit.log`，复跑 gate `rc=0`。
- `verify_no_hyperparam_bias` 仍在每次 `push/exec/launch/commit` 上机械校验：
  `activation_counts` 不得进入任何几何路由分数、`hit_increment` 必须恒为 `1.0`。

---

## §7 环境与常用命令

**本地**：Windows `F:\Penrose`，Python `E:\miniconda\envs\NNpython\python.exe`
**远端**：`ai-pilot.Penrose` → `/home/coder/Penrose`，conda `penrose`，A100

```powershell
$PY = 'E:\miniconda\envs\NNpython\python.exe'
& $PY audit_integrity_gate.py                                   # 门禁（改核心/提交前），期望 rc=0
& $PY test_remote.py --stage 7 --device cpu --out-dir workspace\experiment_log\<exp>\stage7
& $PY workspace\regress_v224.py                                 # 零回归（~100 s，本地 CPU）
python remote_bridge.py push; python remote_bridge.py exec "python test_remote.py --stage 7"
# 长跑：launch {quick|full} <RUN> 后立刻结束本轮（ANTI-POLLING PROTOCOL）
```

**归档约定**：每次探针/训练结束 → `workspace/experiment_log/<exp>/` 存脚本快照 + 完整 JSON/日志 +
`report_*.md`；新洞见追加 `学术发现.md`；README 只保留白皮书级账本。

---

## §8 诚实声明

1. 本轮所有数字来自**本地 CPU**（`--device cpu`），**没有**在 A100 上复跑；跨设备一致性未验证。
2. Stage-7 官方门禁为 `stage_pass=false`：**没有**为了好看而修改任何判据或阈值。
3. `penrose_v2/__init__.py.__version__` 仍是 `2.2.2`，与 README 声称的 v2.2.4 存在版本串不一致（实现与文档是 v2.2.4）。
4. T3 的 `flip_amplitude_aligned=null` 是**测量取不到读数**，不是"模型没有分叉能力"——行为侧 3/3 且 `step_residual=0.0` 已实测。
5. 本轮未改动任何封印核心文件的内容（只重写了 `.clinerules` 并走官方重封印流程）。
6. 工作流规则（规则 13 由「Plan-Mode-Only」改为「Act-Mode 自治」）是**用户在当前对话中明确授权**的改动，
   经 `--unlock` → 编辑 → `--seal --rotate` 官方流程重封印，审计日志与哈希变更均可复查；
   反奖励黑客红线与两条 Penrose 公理**未被削弱**，仅移除了"必须等 Plan Mode 批准"的流程闸门。
