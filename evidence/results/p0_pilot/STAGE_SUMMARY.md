# Phase C' + P0 pilot 阶段总结（2026-07-11）

## P0 pilot 检查点（vs 预登记）
| 检查点 | 判据 | 实测 | 判定 |
|---|---|---|---|
| ratio | ≤0.20 | 0.040 | ✓ |
| proxy≥2 | ≥5% | 23.2% | ✓ |
| essential recall | ≥0.85 | **0.850（初判）→ 0.922（matcher 假阴性修正后，官方口径，修正链见文末 lineage 附录）** | ✓ |
| P(essential\|proxy) | 产出 | **平坦（0.54–0.76%）——频率对效用零预测力** | ✓ 关键发现 |
| n_error | ≤1% | 0 | ✓ |

## Phase C'（vs 预登记）
G1' 1.00/下界0.886（n=30 欠采样）✓；G2' 1/60 ✓；跨模型一致率 0.767 **✗**（但跨家族 AUC 0.862-0.872 恒定→循环性驳倒）；成组淘汰模拟 100% 簇覆灭→簇保护必修。

## 探针地板实验（n=20 题@50% 预算）
- **QA 噪声标定**：两个机制相同的随机条件差 26pp（n=19）——单点 QA 对比在此规模无判定力，主实验必须靠 n=99+种子+机制指标。
- **机制级结果（essential 存活率）**：raw-irr 排序 **0.48 < random 0.64**——裸 irr 当 KEEP 排序器**劣于随机**。
- **根因（诊断实锤）**：essential 的 irr 均值 0.55 **低于**全体 0.63；全 store 43.8% 记忆 irr=1.0（一次性用户琐事：唯一、非世界知识、无兄弟 → 满分），把 0.5 档的 essential 挤出预算。**唯一性≠价值——V2 负面结果与 reframe §4 预登记缺陷一致**（codex 三审措辞校准："理论的胜利"过头——被验证的只是 V2 当排序器会坏，V1/frontier 待决定性验证；M2.7 偏软/簇缺陷未修/50% 预算可能已深过 frontier 等平凡解释未排干净）。
- 地板判据（randscore≈randevict）按构造自动满足（两条件机制相同）——地板设计本身偏弱，如实记录。

## 阶段裁决
预登记决断门（"全过才重写主文档"）**未满足**：C' 形式 FAIL（一致率）+ V2 负面预览。重写继续冻结。

**但方向没有死**：irr 探针作为"分离世界知识/冗余 vs 用户唯一事实"的信号成立（跨家族 AUC 稳健）；死掉的是"裸 irr 当排序器"（本来就是预登记要淘汰的 V2 变体）。

## 阶段教出的论文级洞察
1. 频率对效用零预测力（平曲线）+ criticality 无靶（audit 已证）+ 裸 irr 逆向 → **在此 benchmark 上未发现稳健的 query-agnostic 标量价值排序器**（nonexistence 主张过强，codex 三审降格；证据三条同向但同源，外推边界=本 benchmark/本 store/窄 mf 动态范围）——这正是 oracle-gap/query-conditioned 论证的经验版本。
2. irr 的正确角色是**安全淘汰的通行证**（irr≈0 的 ~26% 可证明近免费删除：世界知识+冗余），不是保留价值的排序器。"safe-eviction frontier"叙事候选：预算浅时只删可证明免费的；预算深过 frontier 后任何 query-agnostic 方法都被迫盲选——用 oracle gap 量化该不可约代价。
3. V1（PV_base × irr 作损失乘子）仍未测——但 PV_base 在本 benchmark 的信号源（频率平、类型缺）本身存疑，需要设计决策。

## codex 三审裁决（2026-07-11，全文见 session 记录）
1. V2 应验诚实、"理论的胜利"过头；2. frontier=预注册的缩主张（时间线可钉死），26% 须译成绝对 token+近零损失区间；3. nonexistence 降格为 no-evidence-on-this-benchmark；4. V1 未死（未跑过），PV_base 优先试 temporal_scope/持续性承诺，关键消融 const×irr vs PV_base×irr；5. 三组决定性实验（frontier 修正多预算扫描 / V1 家族正面跑 / 去 ssa 分题型切片）后仍无果 → 切 frontier+oracle gap+testbed 提前，论文转评估/机制型。主文档继续冻结。

---

## 附录：essential recall 的 metric lineage（官方口径，可复述）

1. **0.850（初判，2026-07-11）**：严格 lexical matcher（content-word cov≥0.6 对单条 canonical）对 167 条 essential 判 25 miss。
2. **逐条人工审计（RECALL_AUDIT.md）**：25 miss = 9 条 ssa 结构性（"记用户 vs 记对话"定义边界，非抽取失败）+ 16 条非结构性；16 条中 **12 = matcher 假阴性**（事实被拆成多条记忆、组合可完全恢复；相对日期措辞差异）、2 = partial loss、2 = 真抽取丢失（Keisei 票价=assistant 世界知识出现在 multi-session、New Yorker 枚举丢项）。
3. **0.922（修正后官方口径）**：154/167，把 12 条 matcher 假阴性计回。排除 9 条 ssa 结构性后非结构真丢失 1/167（0.975 上界仅作参考，不作官方口径）。
4. 衍生动作：三件套 prompt 修改预登记（枚举保护/采纳的 assistant 事实/相对日期归一化）→ 2026-07-12 已实现并回归中；ssa 结构性缺口走 D2 → smoke 证伪 Layer A → 六审改道（见下方更新块）。

## 2026-07-12 更新块（本文件其余部分为 07-11 快照，勿回写）

- **G1' 补样 PASS**：n=52，recall 0.962，CI 下界 0.87（GLM 1024→4096 token 修复后重跑）——07-11 表中 "n=30 欠采样" 已过时。
- **all-store QA 锚点**：0.860（80/93，0 error）——25× 压缩费 4.2pp（vs FC 0.902）。
- **I(essential; freq) = 1.8e-5 bit**，处于 1000-permutation null 第 10 百分位（图 1 配数）。
- **D2 Layer A smoke 三档全 FAIL**（`layer_a_smoke/RESULTS.md`）→ codex 六审撤回 D2，改走"采纳的 assistant 事实"强化 + 诚实边界；同时曝光 judge 假阳性（M2.7-hs 4/18）与 DeepSeek temp=0 非确定 → 已写入 Baseline_Plan §2 修正案（judge contains-gold 副检 + 关键行 ×3 子样本稳定性审计）。
