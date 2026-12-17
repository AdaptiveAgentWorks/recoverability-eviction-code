# Post-hoc cache-lineage sensitivity

> 事后诊断；全量 v2 仍是冻结的主分析。本分析不修改 probe labels，不恢复质量门，不评估修正后的 policy。

- 在读取 sensitivity QA outcomes 前验证冻结 manifest（SHA256 `9522a5cc25730e3508c7c62f8bc323e0d4c363bf9f3f3b1cadc24f19a63f061f`）：全部 18 invalid sidecars 的 17 个 qids，含 16 answerable 和 1 abstention。
- 统一从所有 method、budget、seed 排除这些 qids；不按效果、当前 glob 次序或 12 个可覆盖 valid cache 的旁档子集挑选。
- 与 v2 相同 B=10000、原 seed=20260813、配置和 RNG 顺序；新增组内诊断 seed=20260908。所有 paired comparisons 要求双方预期 seeds 完整。
- Full 与 subset 都是 observed complete-case estimates；原矩阵仍有 4 个缺失 answerable outcomes，未追加调用或填补。
- 正向子集结果只说明已观测收益不完全依赖这些有 cache 异常的 stores，不解除完整协议的历史缺口。

## co_check

| paired safe-first − random | full frozen | excluded qids | full n / subset n |
|---|---:|---:|---:|
| @0.75 | +0.0865 [+0.0560, +0.1163] | +0.0844 [+0.0543, +0.1145] | 470/454 |
| @0.5 | +0.0547 [+0.0235, +0.0860] | +0.0508 [+0.0199, +0.0824] | 469/453 |

| excess-DiD | full frozen | excluded qids | subset low/high n |
|---|---:|---:|---:|
| freq@0.75 | +0.0443 [-0.0566, +0.1442] | +0.0504 [-0.0523, +0.1520] | 252/80 |
| freq@0.5 | +0.1602 [+0.0458, +0.2769] | +0.1649 [+0.0447, +0.2821] | 252/80 |
| safe_first@0.75 | -0.1107 [-0.2007, -0.0180] | -0.1107 [-0.2030, -0.0157] | 253/80 |
| safe_first@0.5 | -0.1008 [-0.1825, -0.0204] | -0.0974 [-0.1815, -0.0154] | 252/80 |

组内 CI 为 post-hoc unadjusted；跨 0 不是等效或无伤害。下表两方法均值在相同 complete qids 上计算。

| subset condition / group | method / random | delta [95% CI] | n |
|---|---:|---:|---:|
| freq@0.75/low | 0.4048/0.4802 | -0.0754 [-0.1310, -0.0185] | 252 |
| freq@0.75/high | 0.6000/0.6250 | -0.0250 [-0.1125, +0.0583] | 80 |
| freq@0.5/low | 0.2897/0.2963 | -0.0066 [-0.0635, +0.0503] | 252 |
| freq@0.5/high | 0.6000/0.4417 | +0.1583 [+0.0542, +0.2625] | 80 |
| safe_first@0.75/low | 0.5929/0.4822 | +0.1107 [+0.0711, +0.1489] | 253 |
| safe_first@0.75/high | 0.6250/0.6250 | +0.0000 [-0.0833, +0.0833] | 80 |
| safe_first@0.5/low | 0.3770/0.2963 | +0.0807 [+0.0384, +0.1243] | 252 |
| safe_first@0.5/high | 0.4250/0.4417 | -0.0167 [-0.0875, +0.0542] | 80 |

全部 method accuracy、survival、seed alignment 和 summary comparison 亦保留在 analysis.json 的 scores/comparison。

## judge_only

| paired safe-first − random | full frozen | excluded qids | full n / subset n |
|---|---:|---:|---:|
| @0.75 | +0.0929 [+0.0617, +0.1227] | +0.0910 [+0.0595, +0.1219] | 470/454 |
| @0.5 | +0.0583 [+0.0263, +0.0903] | +0.0545 [+0.0213, +0.0876] | 469/453 |

| excess-DiD | full frozen | excluded qids | subset low/high n |
|---|---:|---:|---:|
| freq@0.75 | +0.0766 [-0.0294, +0.1818] | +0.0724 [-0.0337, +0.1759] | 252/80 |
| freq@0.5 | +0.1839 [+0.0641, +0.3076] | +0.1958 [+0.0729, +0.3175] | 252/80 |
| safe_first@0.75 | -0.0670 [-0.1619, +0.0284] | -0.0609 [-0.1567, +0.0350] | 253/80 |
| safe_first@0.5 | -0.0612 [-0.1457, +0.0223] | -0.0462 [-0.1305, +0.0366] | 252/80 |

组内 CI 为 post-hoc unadjusted；跨 0 不是等效或无伤害。下表两方法均值在相同 complete qids 上计算。

| subset condition / group | method / random | delta [95% CI] | n |
|---|---:|---:|---:|
| freq@0.75/low | 0.4563/0.5370 | -0.0807 [-0.1389, -0.0238] | 252 |
| freq@0.75/high | 0.6875/0.6958 | -0.0083 [-0.1000, +0.0792] | 80 |
| freq@0.5/low | 0.3333/0.3333 | +0.0000 [-0.0595, +0.0595] | 252 |
| freq@0.5/high | 0.7000/0.5042 | +0.1958 [+0.0875, +0.3000] | 80 |
| safe_first@0.75/low | 0.6456/0.5389 | +0.1067 [+0.0672, +0.1462] | 253 |
| safe_first@0.75/high | 0.7417/0.6958 | +0.0458 [-0.0417, +0.1292] | 80 |
| safe_first@0.5/low | 0.4087/0.3333 | +0.0754 [+0.0304, +0.1217] | 252 |
| safe_first@0.5/high | 0.5333/0.5042 | +0.0292 [-0.0417, +0.1000] | 80 |

全部 method accuracy、survival、seed alignment 和 summary comparison 亦保留在 analysis.json 的 scores/comparison。

## 覆盖与验证

| subset config | any-result qids / complete qids | missing seeds |
|---|---:|---|
| safe_first@0.75 | 454/454 | {} |
| safe_first@0.5 | 454/454 | {} |
| random@0.75 | 454/454 | {} |
| random@0.5 | 454/453 | {'gpt4_7abb270c': [0]} |
| freq@0.75 | 453/453 | {'gpt4_61e13b3c': [0]} |
| freq@0.5 | 454/454 | {} |
| bm25@0.75 | 454/454 | {} |
| bm25@0.5 | 453/453 | {'gpt4_7abb270c': [0]} |
| session_summary@1.0 | 453/453 | {'8c18457d': [0]} |
| allstore@1.0 | 454/454 | {} |

- PASS：18 个旁档、17 qids 和来源 SHA 校验先于 QA 读取；全部排除 qids 无方法结果残留。
- PASS：bounded exclusion/identity/seed fixtures；两计分口径完整 seed 和 paired-group 同 qids 复核。
- PASS：所有原始 inputs 与 v2 full result 在分析前后 hash 不变；未调用 v2 full replay（子集不应等于全量）。
- `analysis.json` 绑定合同、排除名单、原分析及代码、输入、配置与环境；原 error counts 单独保存在 full_matrix_historical_errors。
