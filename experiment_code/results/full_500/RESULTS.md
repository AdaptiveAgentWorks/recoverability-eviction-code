# 500 全量主实验终版结果(2026-07-17)

预登记出处:`WellPacked_Baseline_Plan.md` §0/§2(修正案)/§4;`WellPacked_Paper_Plan_v2.md` §5。判定叙述规则:CI 跨 0 一律写"噪声范围内,差异不显著"。

## 当前结论状态

- 状态:**两条主线均获支持**(frontier 主对比 + 频率启发式受控证伪@深预算)
- 本轮判定覆盖:safe_first / random / freq / allstore × keep{75%, 50%} × 500 题(seed×3 于 safe_first/random)
- 后补已完成:BM25 query-aware 对照与 session-summary baseline（见下文补充判定）。
- MemRefine adapted reproduction 已完成可审计裁决：MR-v1/v1.1 首 pair 各两次均返回 fenced JSON，accepted action=0；按预注册 stop rule 记为 provider-blocked，不产生性能数字。controlled testbed 旧结果不作为论文证据。

## 主表(answerable,judge-only 主口径 [qid-clustered bootstrap 95% CI],judge∧contains-gold 副口径)

| 行 | n | keep 75% | keep 50% | 副口径 75/50 | 存活 75/50 |
|---|---|---|---|---|---|
| FC 全上下文(锚,2026-07-09) | 500 | 0.902 | — | — | — |
| allstore(无淘汰锚) | 470 qids / 470 runs | 0.796 [0.760, 0.832] | — | 0.713 | 1.000 |
| **safe_first(主方法)** | 470 qids / 1410 runs | **0.683 [0.647, 0.719]** | **0.448 [0.416, 0.480]** | 0.606 / 0.391 | 0.903 / 0.638 |
| random(honest default) | 470 qids / 1410/1409 runs | 0.590 [0.557, 0.623] | 0.389 [0.359, 0.420] | 0.519 / 0.336 | 0.811 / 0.567 |
| freq(反面教材) | 469/470 qids | 0.546 [0.501, 0.593] | 0.445 [0.400, 0.489] | 0.480 / 0.385 | 0.738 / 0.599 |
| bm25(query-aware 对照,不同评测模式) | 470/469 qids | 0.774 [0.736, 0.813] | 0.748 [0.708, 0.787] | 0.681 / 0.655 | 0.968 / 0.915 |
| session-summary(扁平摘要 baseline,~2.9K tok) | 469 qids | 0.704 [0.661, 0.744](单点) | — | 0.593 | 0.370* |

退化链:0.902(FC 103K tok)→ 0.796(store 4.6K tok,22× 压缩)→ 0.683(@75%)→ 0.448(@50%)。

## 判定四(补):session-summary baseline——诚实定位注记(2026-07-18 晨追加)

- 每 session ≤60 token 扁平摘要(M2.7),store 中位 **2,915 tok(35× 压缩)**,QA = **0.704 [0.661,0.743]**;n_error=1 显式残留。
- **诚实读数**:在相近 token 预算下,扁平摘要优于"结构化 store + 淘汰"——ss@2.9K 0.704 vs safe_first@~3.5K 0.683(CI 重叠,不显著)vs safe_first@~2.3K 0.448(显著)。但 **allstore@4.6K 0.796 显著高于 ss(+9.2pp)**:条目化 store 在自然尺寸下占优,淘汰使其退化快于摘要退化。
- 论文定位含义:①本文主张限定在 **store-eviction 机制内**(safe frontier / 残差无信号 / 边信息代价),这些判定不受 ss 行影响;②"为什么不直接摘要"有了正面数字:预算充足时条目化赢(0.796 vs 0.704),深淘汰时摘要赢——**混合式(摘要充当淘汰残差的有损 backing store)是自然后续**,写进 discussion 而非藏起来。
- *ss 的 lexical 存活 0.370 系 matcher 假阴性(摘要改写破坏词面匹配,QA 0.704 证明信息在)——survival 列对 ss 不可比,标星注明。

## 判定三(补):query-aware 对照(BM25)——边信息代价的操作化(2026-07-17 晚追加)

- BM25(给定问题对同一批 store 按相关性保留 top-k)@50% 预算 = **0.748 [0.707,0.786]**,逼近 allstore 0.796——query 已知时 50% 预算几乎无损。
- 与最优 query-agnostic 策略的差:**+9.2pp @75% / +30.1pp @50%**——"不知道 query"的代价随预算收紧急剧放大,这是柱 3(Wyner-Ziv 边信息)的直接经验量化,也是 oracle gap(57 tok ≈ 104K)的中间锚点。
- 口径注意:BM25 是**不同评测模式**(query-conditioned),不与淘汰策略同列排名,单列呈现;n_error 残留 3(确定性 empty-content,累计入 residual 记录)。

## 判定一:frontier 主对比(safe_first vs random)

- QA paired qid bootstrap：**+9.3pp @75% [ +6.2,+12.3 ] / +5.8pp @50% [ +2.6,+9.0 ]**，两预算均不跨 0；多 seed 先在题内求 expected-seed score，不把 1410 行当独立样本。副口径同向(+8.7/+5.5pp)——非 judge 假阳性产物。
- 存活:+9.2pp / +7.3pp。
- **×3 稳定性审计(修正案):0/6 seed×预算组合翻转**,safe_first seed 极差 3.7pp(k75)/2.1pp(k50)。
- 与 pilot 对照:方向复现,幅度收窄(pilot +25/+18pp → 500 +9.3/+5.8pp)——pilot 存在小样本膨胀,以 500 数字为准。

## 判定二:预登记假设 3(freq 伤低频题)

- **excess-DiD(freq−random)@50% = +0.184 [+0.064, +0.308],显著**(B=10000，按 low/high 分层 qid bootstrap);@75% = +0.077 [−0.029, +0.182],噪声范围内不显著(淘汰压力不足)。
- **共同主分析**(logistic,cond×log2(1+min_mf) + k + 题型):@50% 交互 +0.580(p=0.019)显著;@75% p=0.16 不显著。
- 机制闭环:freq@50% 的 essential 存活 low 0.536 vs high 0.771(excess gap vs random = +0.135)——频率启发式选择性杀死低频 essential。
- 对照:safe_first excess-DiD @75/50 = −0.067/−0.061,CI 均跨 0(噪声内不显著)——主方法无低频偏害。

## 分组明细(judge-only)

| 行@预算 | low | mixed | high |
|---|---|---|---|
| allstore | 0.752 | 0.849 | 0.864 |
| safe_first@75 | 0.646 | 0.728 | 0.733 |
| random@75 | 0.538 | 0.630 | 0.691 |
| freq@75 | 0.460 | 0.635 | 0.691 |
| safe_first@50 | 0.413 | 0.468 | 0.527 |
| random@50 | 0.331 | 0.437 | 0.506 |
| freq@50 | 0.332 | 0.524 | 0.691 |

(freq@50 的 low/high 剪刀差 0.332 vs 0.691 为全表最大——反面教材主图素材。)

## 数据完整性与事件记录

- 覆盖:7,496/7,500 配置(99.95%);**4 配置确定性失败**(3 题的 empty QA content,`residual_errors.json` 显式记录,不计入)。
- **重复行事件**:07-17 下午存在并行会话同时写 predictions,产生 1,584+2 重复行;以 (mode,budget,seed,qid) keep-first 去重,完整原文件存 `qa_predictions_with_dups.jsonl.bak`。
- ST-01 统计冻结只读取当前 canonical predictions：raw=8,998、keep-first deduplicated=8,996、当前文件内重复 2 行；random@50 有 1 个 qid 缺 seed 0，method row 报 470 qids/1409 runs，safe-first paired comparison 使用 469 个三-seed 完整 qids。
- 自检门:500 开跑前以 pilot 99 题端到端复现通过(`results/p0_pilot/qa_selfcheck/`,dd60af0):safe_first 0.7634/0.5055 vs pilot 0.7527/0.5269;keep_set 语义为 pilot v1_family 逐字复刻(`v1_family_recovered.py`,survival 逐位复现);random@75 偏差经 ×3 重复判为 QA 非确定性(sd≈2.3pp)。

## 可复现性记录

- 代码:runner `scripts/qa_rows.py`、旧分析 `scripts/analyze_500.py`、统计冻结 `scripts/analyze_qid_clustered_v1.py`;ST-01 证据 `stats_qid_clustered_v1/{analysis.json,RESULTS.md}`；stores `results/full_500/stores/`(2a8ca1f,vtight3-2026-07-12 统一);探针分数 `probe_b2/scores_b2.json`(B2 协议,40d461e 采纳)
- 模型:QA=deepseek-v4-pro(Ark);judge=MiniMax-M2.7-highspeed + contains-gold 归一化副检;构造/探针=MiniMax-M2.7(标准)
- temp=0 全程;**QA 端非确定已实证**(sd≈2.3pp/行集),故所有主张以 CI/重复审计背书;数据 SHA256 见 data/DATA.md;运行日期 2026-07-16~17
- 判分主口径 = judge ∧ contains-gold(归一化);judge-only 并列报告(与 pilot 可比列)
