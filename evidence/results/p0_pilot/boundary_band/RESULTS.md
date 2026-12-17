# boundary-band 成本试跑(500 前置件 5,2026-07-12)

预登记(codex 五审定值,Paper_Plan_v2 §7):目标预算点 essential-survival 绝对损失 ≤1pp 且 probe 调用量降 ≥50%,否则付全 probe 成本。策略定义先写死于 `scripts/boundary_band_trial.py` 头注。

## 设置

- 参照 R = DS-primary 双问探针打满 pilot 全量 **21,716 items × 2 问 = 43,432 次 DS 调用,n_error=0**(顺带实证了 500 规模 ~22 万次的计划估算:500 题约 ×5)。
- Band 策略共同前置:M2.7 双问全扫(43,432 次,单价 ~1/10,复用 probe_floor 已有缓存)。
- 存活口径与 frontier 一致:essential 锚定(cov≥0.6)+ 硬簇保护(+2.0 豁免)+ 按 irr 分数 keep top-k;唯一自由度 = 每 item 分数来源。评估 75 题(有 essential 锚定的 pilot 题)。

## 验收表

| 策略 | 定义 | keep75% 存活 | keep50% 存活 | vs R 损失(pp) | DS 调用 | 降幅 | 判定 |
|---|---|---|---|---|---|---|---|
| R | DS 双问全量 | 0.795 | 0.417 | — | 43,432 | — | 参照 |
| **B1** verify-safe | DS 只复核 M2.7 判 safe 的 item | 0.780 | 0.543 | **+1.6** / −12.6 | 7,740 | 82% | **FAIL**(75% 点超 1pp) |
| **B2** partial-band | DS 只复核 verdict=partial 的问 | 0.843 | 0.425 | **−4.7 / −0.8** | 10,212 | **76%** | **PASS** ✅ |
| B3 m27-only | 纯 M2.7,零 DS | 0.827 | 0.622 | −3.1 / −20.5 | 0 | 100% | 参考点 |

安全池一致性:agree 19,713/21,716(90.8%);M2.7-only-safe 1,391、DS-only-safe 612。

## 判定与采用

**B2 通过预登记验收,采用为 500 的探针协议**:M2.7 双问全扫 → 任一问 verdict=partial 的进 DS 复核(该问以 DS 为准)→ min() 合成 irr。500 规模成本从 ~22 万次 DS 降到 ~5 万次 DS + ~22 万次 M2.7(便宜档)。

## 诚实注记(不过度解读)

1. B2 在 keep75 比参照 R 存活**更高**(+4.7pp)、B3(纯 M2.7)也在两点高于 R——"DS-primary = 质量上界"这一试跑前设并不成立;本试跑只授权成本结论(B2 达标),**不**授权"哪家 prober 排序更优"的质量结论(需 500 的机制表+QA 端到端验证)。
2. 本试跑只测了 essential-survival 轴,未重测安全池精度轴(被删项的 info-survival 0.94–1.00 来自此前 frontier 口径);500 主实验按原计划两轴都报。
3. n=167 essential 锚定、75 题;1pp ≈ 1.7 条 essential,分辨率有限但为预登记口径。

## 可复现性

- 代码 commit:c18b3c1 时点;脚本 `scripts/`(runtime load_keys);DS=deepseek-v4-pro(Ark,temp=0,max 2048)、M2.7 verdict 复用 probe_floor llm_cache
- 数据:pilot 99 store(tight_consolidated,pre-三件套版本——与 frontier 同底,保证可比);随机性:无(确定性排序+固定簇保护)
- 运行日期:2026-07-12;n_error=0;世界问复用 frontier ds_cache 命中约 1.2K 条
