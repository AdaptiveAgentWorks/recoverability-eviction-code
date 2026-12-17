# Paper A REV-01：双口径离线修正

> 2026-09-08 授权的事后统计修正与诊断；不声称新预登记，无模型调用。

- Primary：existing `label = judge and contains_gold is not False`；secondary：`judge`。
- 短参考答案的 literal-containment 副检可能拒绝正确改写；本次校验字段合同，不重新裁决语义正确性。
- 原统计 B=10,000, seed=20260813，保持 v1 配置与 RNG 顺序；新增诊断独立 seed=20260908。
- 以 qid 为单位；先对题内 seed 平均。每个 paired contrast 仅纳入双方全部预期 seeds 的 qids。
- method row 为与 v1 一致的 available-seed descriptive estimate，不能误称全矩阵零 error；缺失不填成错或对。
- 8998 raw / 8996 unique rows；重复记录仅 hyp 不同、统计字段一致。answerable missing rows=4。
- FC、capability、M3 的 judge-only anchors 不放入 co-check 列，不以混合口径计算 gap。

## co_check (primary)

| condition | accuracy [95% CI] | qids/runs | essential survival [95% CI] |
|---|---:|---:|---:|
| safe_first@0.75 | 0.6057 [0.5667, 0.6440] | 470/1410 | 0.9027 [0.8839, 0.9209] |
| safe_first@0.5 | 0.3908 [0.3582, 0.4241] | 470/1410 | 0.6376 [0.6109, 0.6634] |
| random@0.75 | 0.5191 [0.4844, 0.5546] | 470/1410 | 0.8114 [0.7926, 0.8297] |
| random@0.5 | 0.3362 [0.3057, 0.3667] | 470/1409 | 0.5668 [0.5404, 0.5931] |
| freq@0.75 | 0.4797 [0.4328, 0.5245] | 469/469 | 0.7377 [0.7010, 0.7727] |
| freq@0.5 | 0.3851 [0.3404, 0.4277] | 470/470 | 0.5994 [0.5589, 0.6389] |
| bm25@0.75 | 0.6809 [0.6383, 0.7234] | 470/470 | 0.9679 [0.9533, 0.9810] |
| bm25@0.5 | 0.6546 [0.6098, 0.6972] | 469/469 | 0.9151 [0.8897, 0.9385] |
| session_summary@1.0 | 0.5928 [0.5480, 0.6375] | 469/469 | 0.3702 [0.3316, 0.4092] |
| allstore@1.0 | 0.7128 [0.6723, 0.7532] | 470/470 | 1.0000 [1.0000, 1.0000] |

### Paired safe-first − random

| budget | safe-first / random (same qids) | delta [95% CI] | n |
|---|---:|---:|---:|
| 0.75 | 0.6057/0.5191 | +0.0865 [+0.0560, +0.1163] | 470 |
| 0.5 | 0.3916/0.3369 | +0.0547 [+0.0235, +0.0860] | 469 |

### Excess-DiD 与同 qids 分组分解

Estimand = mean(method−random)_high − mean(method−random)_low；与 FC-relative excess-DiD 代数等价，FC 项抵消。

| condition | excess-DiD [95% CI] | low n / high n |
|---|---:|---:|
| freq@0.75 | +0.0443 [-0.0566, +0.1442] | 261/81 |
| freq@0.5 | +0.1602 [+0.0458, +0.2769] | 261/81 |
| safe_first@0.75 | -0.1107 [-0.2007, -0.0180] | 262/81 |
| safe_first@0.5 | -0.1008 [-0.1825, -0.0204] | 261/81 |

以下组内 CI 为 post-hoc、不作多重比较校正；跨 0 表示未检出差异，不是等效或没有伤害。

| condition / group | method / random (same qids) | delta [95% CI] | n |
|---|---:|---:|---:|
| freq@0.75 / low | 0.4100/0.4789 | -0.0690 [-0.1239, -0.0153] | 261 |
| freq@0.75 / high | 0.5926/0.6173 | -0.0247 [-0.1111, +0.0576] | 81 |
| freq@0.5 / low | 0.2912/0.2950 | -0.0038 [-0.0587, +0.0524] | 261 |
| freq@0.5 / high | 0.5926/0.4362 | +0.1564 [+0.0494, +0.2593] | 81 |
| safe_first@0.75 / low | 0.5916/0.4809 | +0.1107 [+0.0725, +0.1489] | 262 |
| safe_first@0.75 / high | 0.6173/0.6173 | -0.0000 [-0.0823, +0.0823] | 81 |
| safe_first@0.5 / low | 0.3793/0.2950 | +0.0843 [+0.0434, +0.1264] | 261 |
| safe_first@0.5 / high | 0.4198/0.4362 | -0.0165 [-0.0864, +0.0535] | 81 |

### Session-summary − safe-first@75（post-hoc）

同 469 个 complete qids：summary=0.5928, safe-first=0.6048; Δ=-0.0121 [-0.0576, +0.0327]。
表示与实际预算同时不同；不是 equal-budget policy ranking，也不是 equivalence test。

### Seed alignment

旧 independent seed aggregates 与真正同 qids 的差值并列；全量数值见 JSON。

- @0.75: legacy={'0': 0.09148936170212763, '1': 0.057446808510638214, '2': 0.11063829787234047}; aligned={'0': 0.09148936170212763, '1': 0.057446808510638214, '2': 0.11063829787234047}; n=470 per seed.
- @0.5: legacy={'0': 0.06311754298416733, '1': 0.01702127659574465, '2': 0.08297872340425533}; aligned={'0': 0.06396588486140725, '1': 0.017057569296375308, '2': 0.08315565031982941}; n=469 per seed.
- Complete-qid aligned reversals: 0/6.

## judge_only (secondary)

| condition | accuracy [95% CI] | qids/runs | essential survival [95% CI] |
|---|---:|---:|---:|
| safe_first@0.75 | 0.6830 [0.6468, 0.7191] | 470/1410 | 0.9027 [0.8839, 0.9209] |
| safe_first@0.5 | 0.4475 [0.4156, 0.4801] | 470/1410 | 0.6376 [0.6109, 0.6634] |
| random@0.75 | 0.5901 [0.5567, 0.6227] | 470/1410 | 0.8114 [0.7926, 0.8297] |
| random@0.5 | 0.3894 [0.3589, 0.4199] | 470/1409 | 0.5668 [0.5404, 0.5931] |
| freq@0.75 | 0.5458 [0.5011, 0.5928] | 469/469 | 0.7377 [0.7010, 0.7727] |
| freq@0.5 | 0.4447 [0.4000, 0.4894] | 470/470 | 0.5994 [0.5589, 0.6389] |
| bm25@0.75 | 0.7745 [0.7362, 0.8128] | 470/470 | 0.9679 [0.9533, 0.9810] |
| bm25@0.5 | 0.7484 [0.7079, 0.7868] | 469/469 | 0.9151 [0.8897, 0.9385] |
| session_summary@1.0 | 0.7036 [0.6610, 0.7441] | 469/469 | 0.3702 [0.3316, 0.4092] |
| allstore@1.0 | 0.7957 [0.7596, 0.8319] | 470/470 | 1.0000 [1.0000, 1.0000] |

### Paired safe-first − random

| budget | safe-first / random (same qids) | delta [95% CI] | n |
|---|---:|---:|---:|
| 0.75 | 0.6830/0.5901 | +0.0929 [+0.0617, +0.1227] | 470 |
| 0.5 | 0.4485/0.3902 | +0.0583 [+0.0263, +0.0903] | 469 |

### Excess-DiD 与同 qids 分组分解

Estimand = mean(method−random)_high − mean(method−random)_low；与 FC-relative excess-DiD 代数等价，FC 项抵消。

| condition | excess-DiD [95% CI] | low n / high n |
|---|---:|---:|
| freq@0.75 | +0.0766 [-0.0294, +0.1818] | 261/81 |
| freq@0.5 | +0.1839 [+0.0641, +0.3076] | 261/81 |
| safe_first@0.75 | -0.0670 [-0.1619, +0.0284] | 262/81 |
| safe_first@0.5 | -0.0612 [-0.1457, +0.0223] | 261/81 |

以下组内 CI 为 post-hoc、不作多重比较校正；跨 0 表示未检出差异，不是等效或没有伤害。

| condition / group | method / random (same qids) | delta [95% CI] | n |
|---|---:|---:|---:|
| freq@0.75 / low | 0.4598/0.5364 | -0.0766 [-0.1328, -0.0204] | 261 |
| freq@0.75 / high | 0.6914/0.6914 | +0.0000 [-0.0905, +0.0864] | 81 |
| freq@0.5 / low | 0.3333/0.3321 | +0.0013 [-0.0562, +0.0613] | 261 |
| freq@0.5 / high | 0.6914/0.5062 | +0.1852 [+0.0741, +0.2881] | 81 |
| safe_first@0.75 / low | 0.6463/0.5382 | +0.1081 [+0.0687, +0.1476] | 262 |
| safe_first@0.75 / high | 0.7325/0.6914 | +0.0412 [-0.0453, +0.1276] | 81 |
| safe_first@0.5 / low | 0.4138/0.3321 | +0.0817 [+0.0370, +0.1265] | 261 |
| safe_first@0.5 / high | 0.5267/0.5062 | +0.0206 [-0.0535, +0.0905] | 81 |

### Session-summary − safe-first@75（post-hoc）

同 469 个 complete qids：summary=0.7036, safe-first=0.6823; Δ=+0.0213 [-0.0242, +0.0654]。
表示与实际预算同时不同；不是 equal-budget policy ranking，也不是 equivalence test。

### Seed alignment

旧 independent seed aggregates 与真正同 qids 的差值并列；全量数值见 JSON。

- @0.75: legacy={'0': 0.09361702127659577, '1': 0.05957446808510636, '2': 0.12553191489361692}; aligned={'0': 0.09361702127659577, '1': 0.05957446808510636, '2': 0.12553191489361692}; n=470 per seed.
- @0.5: legacy={'0': 0.06086285895749216, '1': 0.02340425531914897, '2': 0.08936170212765954}; aligned={'0': 0.061833688699360345, '1': 0.023454157782516027, '2': 0.08955223880597019}; n=469 per seed.
- Complete-qid aligned reversals: 0/6.

## 覆盖与验证

| config | complete qids | missing seed(s) |
|---|---:|---|
| safe_first@0.75 | 470 | {} |
| safe_first@0.5 | 470 | {} |
| random@0.75 | 470 | {} |
| random@0.5 | 469 | {'gpt4_7abb270c': [0]} |
| freq@0.75 | 469 | {'gpt4_61e13b3c': [0]} |
| freq@0.5 | 470 | {} |
| bm25@0.75 | 470 | {} |
| bm25@0.5 | 469 | {'gpt4_7abb270c': [0]} |
| session_summary@1.0 | 469 | {'8c18457d': [0]} |
| allstore@1.0 | 470 | {} |

- PASS: all saved score definitions; duplicates agree on score/survival; exact v1 replay.
- PASS: known paired positive, balanced null, known high−low difference, missing/wrong-seed exclusion, inconsistent-label rejection.
- Statistical code/input/config hashes, timestamp, environment and detailed fixture output: `analysis.json` / `validation.json`.
- `historical_errors` 将 error records 与成功重试按 key 对齐；仍缺 4 个 answerable outcome keys，离线分析 n_error=0 不代表原运行 n_error=0。
- Original input artifacts and v1 outputs remain unchanged.
