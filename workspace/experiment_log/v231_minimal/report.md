# Penrose v2.3.1 极简核心实证报告（自动生成）

| 判据 | 阶段 | 结果 |
| :--- | :--- | :--- |
| `exp_a_ironclad_static_scan` | exp_a | PASS |
| `exp_a_atlas_exact_on_learned_kappa` | exp_a | PASS |
| `exp_a_version_semilattice_commutative` | exp_a | PASS |
| `exp_a_version_semilattice_idempotent` | exp_a | PASS |
| `exp_a_exact_rollback_without_hoax` | exp_a | PASS |
| `exp_a_exact_zero_apoptosis` | exp_a | PASS |
| `exp_a_hoax_island_separation` | exp_a | PASS |
| `exp_a_a3_em_gravity_breaks_collision` | exp_a | PASS |
| `exp_b_b1_spontaneous_kappa_spectrum` | exp_b | PASS |
| `exp_b_b2_style_attribution_unseen_work` | exp_b | PASS |
| `exp_b_b2_object_swap_trap` | exp_b | PASS |
| `exp_b_b3_bidirectional_inversion` | exp_b | PASS |
| `exp_b_b4_wrapper_content_invariance` | exp_b | PASS |
| `exp_b_b4_native_format_awareness` | exp_b | FAIL |
| `exp_c_c1_autonomous_speaking` | exp_c | FAIL |
| `exp_c_c2_ntp_continuation` | exp_c | FAIL |
| `exp_c_c3_random_dropout_completion` | exp_c | FAIL |
| `exp_c_c4_hot_plug_and_zero_forgetting` | exp_c | PASS |

**通过 14 / 18**

## exp_b B4：外包壳不变性与原生格式感知

| 包装 | 与 PLAIN 一致率 | 准确率 | 改变预测数 |
| :--- | ---: | ---: | ---: |
| JSON_SIMPLE | 0.9667 | 0.3500 | 2 |
| JSON_NESTED | 0.9500 | 0.3333 | 3 |
| XML_LOG | 0.9500 | 0.3333 | 3 |

## exp_c C1：真实生成样本（如实打印，含失败样例）

| 组 | 提示前缀 | 真值 | 生成 | 停机 | 命中 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| self | `用户：你好/助手：` | `你好，我是彭罗斯。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：你是谁？/助手：` | `我是彭罗斯，一个白盒几何推理核心。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：你的核心原理是什么？/助手：` | `我的核心是环面波包叠加与稀疏编译。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：你和传统大模型有什么区别？/助手：` | `我不靠海量参数，我靠几何真空与稀疏编译。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：你会遗忘吗？/助手：` | `我不会遗忘，卸载版本层即可精确回滚。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：你怎么说话？/助手：` | `我在有向图的候选里选能量最小的字。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：你能解释自己吗？/助手：` | `能，我的每一步都是可审计的几何量。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：你信任计数吗？/助手：` | `不信任，我只信任几何，计数一律为零。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：你的目标是什么？/助手：` | `我的目标是把推理变成可验证的几何场。` | `质数。<EO。<EOS>` | eos | MISS |
| self | `用户：再见/助手：` | `再见，期待下次与你对话。` | `质数。<EO。<EOS>` | eos | MISS |
| disambig | `用户：他很饥饿。他接下来会怎样？/助手：` | `他想吃面包。` | `质数。<EO。<EOS>` | eos | MISS |
| disambig | `用户：天气很炎热。他接下来会怎样？/助手：` | `他想扇扇子。` | `质数。<EO。<EOS>` | eos | MISS |
| disambig | `用户：他很困倦。他接下来会怎样？/助手：` | `他想去睡觉。` | `质数。<EO。<EOS>` | eos | MISS |
| disambig | `用户：他迷路了。他接下来会怎样？/助手：` | `他想看地图。` | `质数。<EO。<EOS>` | eos | MISS |
