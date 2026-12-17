# Paper A ST-01：qid-clustered statistical freeze

> 多 seed 方法先在每个 qid 内求 expected-seed score，再以 qid bootstrap；不把 seed rows 当独立问题。

- Bootstrap：B=10,000，seed=20260813；
- 输入：`results/full_500/qa_rows/qa_predictions.jsonl`，SHA256 `e9501bc18fc9dc08494152aedf37012d046341a468b90b59874950c189aa8b81`；
- 去重：raw=8998，deduplicated=8996，duplicate rows=2；
- random@50 有 1 个 qid 缺 1 个 seed；method row 报实际 coverage，paired comparison 使用 469 个三 seed 完整 qids。

## 主方法与 baselines

| condition | expected-seed accuracy [qid-bootstrap 95% CI] | questions / runs | essential survival [95% CI] |
|---|---:|---:|---:|
| safe_first@0.75 | 0.683 [0.647, 0.719] | 470 / 1410 | 0.903 [0.884, 0.921] |
| safe_first@0.5 | 0.448 [0.416, 0.480] | 470 / 1410 | 0.638 [0.611, 0.663] |
| random@0.75 | 0.590 [0.557, 0.623] | 470 / 1410 | 0.811 [0.793, 0.830] |
| random@0.5 | 0.389 [0.359, 0.420] | 470 / 1409 | 0.567 [0.540, 0.593] |
| freq@0.75 | 0.546 [0.501, 0.593] | 469 / 469 | 0.738 [0.701, 0.773] |
| freq@0.5 | 0.445 [0.400, 0.489] | 470 / 470 | 0.599 [0.559, 0.639] |
| bm25@0.75 | 0.774 [0.736, 0.813] | 470 / 470 | 0.968 [0.953, 0.981] |
| bm25@0.5 | 0.748 [0.708, 0.787] | 469 / 469 | 0.915 [0.890, 0.938] |
| session_summary@1 | 0.704 [0.661, 0.744] | 469 / 469 | 0.370 [0.332, 0.409] |
| allstore@1 | 0.796 [0.760, 0.832] | 470 / 470 | 1.000 [1.000, 1.000] |

## Safe-first vs random（paired qid bootstrap）

- @0.75: Δ=+0.093 [+0.062, +0.123], n_questions=470, qid signs={'tie': 217, 'positive': 180, 'negative': 73}.
- @0.5: Δ=+0.058 [+0.026, +0.090], n_questions=469, qid signs={'positive': 162, 'tie': 201, 'negative': 106}.
- Aligned seed aggregate reversals：0/6。

## Excess-DiD（stratified qid bootstrap）

- freq@0.75: +0.077 [-0.029, +0.182], n_low=261, n_high=81.
- freq@0.5: +0.184 [+0.064, +0.308], n_low=261, n_high=81.
- safe_first@0.75: -0.067 [-0.162, +0.028], n_low=262, n_high=81.
- safe_first@0.5: -0.061 [-0.146, +0.022], n_low=261, n_high=81.
