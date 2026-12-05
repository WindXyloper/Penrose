# legacy_diag — Round-3/4 期一次性诊断输出（`%TEMP%` 归档件）

本目录收存早期（2026-12-05 下午，Round-3/Round-4）在 `%TEMP%` 里的一次性诊断文本，
原文件已从 `%TEMP%` 清除；这里只是**证据留存**，结论均已写入
`../report.md`（Round-4/Round-5 小节）与 `F:\Penrose\学术发现.md`（发现 40–42）。

| 文件 | 来源用途 | 对应结论 |
| :--- | :--- | :--- |
| `w4_data.txt` | W4 三阶段 `(u → v)` 训练样本按 stage 分组打印（`stage=0 count=3` …） | W4 分段常量任务的数据结构（发现 42） |
| `w4_trace.txt` | 闭环 `pin_trace` 逐拍 `h → step → h_next` 轨迹 | 「发射后无法回到原点」= `stall_drift 16`（发现 42） |
| `w4_diag.txt` | `train_exact_zero 8/47`、逐行 `want vs got` 误差 | 平滑插值 vs 分段常量的直接证据（发现 42） |
| `w2_diag.txt` | W2 每颗包的 `nz_train_rows / |W| / κ / 斜向` | 3 自由度细管假粒子（发现 41） |
| `disc.txt` | `sign(h)` 的 8 点离散展开只含 `f=1` / `f=3` 奇次谐波 | `κ`（层级）与 `ω`（层内斜率）正交（发现 44） |
| `gate5.txt` | 当轮 `audit_integrity_gate.py` 输出（`[AUDIT-GATE PASS]`） | 封印与反作弊闸门通过 |

> 注：部分文件原为 GBK 控制台写出，中文注释在 UTF-8 编辑器中可能显示为乱码；数值本身可读。
