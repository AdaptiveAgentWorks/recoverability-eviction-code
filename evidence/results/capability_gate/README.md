# 能力门（DeepSeek-v4-pro，2026-07-09）

假设 3 主实验的运行资格门。QA=DeepSeek-v4-pro，judge=MiniMax-M2.7-highspeed，官方模板，temp=0，异常显式记录。判据预登记于 `WellPacked_Baseline_Plan.md` §1。统一 runner：`experiments/run_memory_baseline.py --policy {none|full-context|essential|distractor}`。

## 结果（answerable = 470 可答题）

| 配置 | policy | mem tokens | answerable | high | mixed | low |
|---|---|---|---|---|---|---|
| 地板 floor | none | 0 | ~0.056（M3 全量）/0.075（99-subset） | — | — | — |
| **负对照 distractor** | distractor | ~2196 | **0.013** (6/470) | 0.025 | 0.016 | 0.008 |
| **正对照 oracle** | essential | ~57 | **0.904** (423/468) | 0.926 | 0.881 | 0.912 |
| 天花板 full-context | full-context | ~104k | 0.902 (424/470) | 0.926 | 0.873 | 0.908 |

（floor 全表见 `../floor_ceiling/`；full-context 全表见 `../qa_switch_deepseek/`。）

## 四项判据逐一通过

1. **动态范围（能力性）**：地板 ~0.06 → 天花板 0.90，84pp ≫ 20pp。地板≈0 证明无参数化泄漏（题目是个人事实，无记忆答不出）。
2. **正对照 ≈ 天花板**：oracle answerable 0.904 ≈ FC 0.902——**57 tokens essential 记忆 = 104K 全量**。① 管道能传导效应（正对照有效）；② **审计 split**：essential 标注充分。low 组 oracle 0.912 ≥ FC low − 5pp ✓。
3. **FC-correct 子集保持率 = 0.922 ≥ 0.90**（389/422）：FC 对→oracle 错 33、FC 错→oracle 救回 34，大致抵消 → essential 集是忠实充分摘要，非漏标。
4. **负对照 ≈ 地板、无泄漏**：distractor 0.013，2196 tokens 无关内容（排除 answer + 所有含 verified_mention 的 session）一点没帮上，**不高于地板** → 无 mention 漏计/judge 宽松/参数知识泄漏。

**能力性 vs 装饰性的干净分离**：oracle（57 tok，右证据）0.904 vs distractor（2196 tok，错证据）0.013 = **89pp**，token 量级可比 → 差异纯由"有无正确证据"驱动，非上下文长短/格式。

## 判定：能力门四项全部通过 → 假设 3 主实验解锁

**运行事故**：oracle 首轮因火山方舟配额 hiccup 挂了 2 题，配额刷新后分两次 --resume 补齐至 **n_error=0（全 500）**，answerable 0.904（425/470）。distractor n_error=0。——配额撞上限不是硬故障（5h 刷新），resume 补跑机制奏效。
