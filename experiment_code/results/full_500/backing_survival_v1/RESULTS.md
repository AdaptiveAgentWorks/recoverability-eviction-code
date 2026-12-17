# Frozen initial-basis survival audit v1

Post-experiment structural diagnostic; zero model calls.

The audit checks 113,478 frozen B2 scores against exact original prompt-addressed M2.7 caches and partial-band DS caches. Four documented provider-refused items retain both first-pass M2.7 channels under the frozen whole-item fallback. A separate invalid-sidecar lineage problem affects 18 items; these are conservatively excluded from the channel-based structural denominator, leaving 113,460 items. No missing or invalid channel is accepted as a semantic `none` verdict.

Every retained set agrees with the original pure `keep_set` function, extracted by AST without importing or executing either runner. Selection receives only item id, memory text, timestamp, mention proxy, frozen score, budget and seed. QA metadata is read only after selection for retrospective coverage and token reporting.

## Interpretation boundary

The supplied basis is the original lexical top eight (shared lowercase alphanumeric tokens; stable canonical tie order). `all / partial / none` counts how many of these supplied neighbors remain. A surviving neighbor is not a sufficient entailment witness; no surviving original neighbor does not prove that no alternate recovery exists. No semantic post-deletion probe or causal error attribution is performed.

The fixed mutual-backing fixture contains two copies of one abstract fact plus two unrelated facts. Each copy is recoverable while the other remains; deleting both at a 50% entry budget removes that fact. This establishes a logical limit of independent initial-store labels, without changing the evaluated policy or estimating semantic failure incidence.

## Invalid-sidecar lineage finding

The frozen DS-stage loader scans `*.json`, including 18 `.invalid1.json` sidecars with no parsed JSON. Its default `none` can overwrite the corresponding valid cache depending on directory iteration order. Of the 18 affected items, strict valid-cache reconstruction disagrees with six saved scores, requires four absent DS responses, and agrees for eight items. The current glob order places 12 sidecars after their valid caches and reproduces all saved scores; this is a mechanism consistent with the artifacts, not proof of the historical execution order.

All 18 items across 17 question IDs are excluded from channel classification regardless of current ordering or QA outcomes. Two have frozen score zero and remain part of the evaluated safe pool (`gpt4_483dd43c.c067`, `gpt4_70e84552_abs.c078`); both agree with strict valid-cache reconstruction. Frozen scores, contexts and policy behavior are unchanged. The exclusion question set and source hashes were frozen in `cache_lineage_exclusions.json` before the downstream sensitivity analysis. Each sidecar, valid verdict, current-order behavior, strict score status and frozen safe-pool membership is listed in `summary.json`.

## Deleted store-full / world-not-full items

Counts pool item incidences across all 500 stores and the prescribed seeds. `store-only` means final store=`full`, world=`partial` or `none`. Deterministic frequency has one seed; safe-first/random have three. These counts are descriptive and are not independent observations for significance tests.

| Policy | Budget | Runs | Deleted store-only | All basis retained | Some retained | None retained |
|---|---:|---:|---:|---:|---:|---:|
| safe_first | 75% | 1500 | 45,245 | 3,877 | 41,366 | 2 (0.00%) |
| safe_first | 50% | 1500 | 45,447 | 130 | 45,064 | 253 (0.56%) |
| random | 75% | 1500 | 11,320 | 1,114 | 10,206 | 0 (0.00%) |
| random | 50% | 1500 | 22,685 | 78 | 22,513 | 94 (0.41%) |
| freq | 75% | 500 | 3,187 | 671 | 2,515 | 1 (0.03%) |
| freq | 50% | 500 | 7,399 | 246 | 7,108 | 45 (0.61%) |

`summary.json` separately reports deleted store-full/world-full items, all safe-pool deletions, entire-pool exhaustion, directed safe-pool basis edges, mutually included safe-pool pairs, and their joint deletions. These lexical links are not claimed to be entailment dependencies. `per_qid_seed.jsonl` provides every question/seed and token count, including reconstructed contexts whose original QA prediction is absent.

## Exact token accounting

Tokenizer: `tiktoken o200k_base`, loaded offline from the official static file and verified against the installed package's expected SHA256. Rendered counts encode the original QA context including bullets, first mention timestamps and newlines, excluding the QA template/question and completion. Text-only counts sum individually encoded memory texts, matching the store-construction definition. Values below pool all 500 stores and prescribed seeds (1,500 contexts per seeded policy/budget; 500 for deterministic policies); seeds are not averaged before these descriptive quantiles. Ratios are medians of per-question/seed ratios to the corresponding all-store context, not ratios of medians. These are entry-count budgets; the tokenizer is an accounting proxy rather than a provider bill.

| Policy | Budget | Rendered median [P05, P95] | Text-only median | Rendered ratio median [P05, P95] |
|---|---:|---:|---:|---:|
| safe_first | 75% | 6,313 [5,363, 7,259] | 3,550 | 0.761 [0.748, 0.772] |
| safe_first | 50% | 4,203 [3,549, 4,830] | 2,361 | 0.507 [0.493, 0.521] |
| random | 75% | 6,230 [5,262, 7,127] | 3,456 | 0.750 [0.737, 0.762] |
| random | 50% | 4,149 [3,501, 4,744] | 2,302 | 0.500 [0.485, 0.514] |
| freq | 75% | 6,256 [5,304, 7,178] | 3,478 | 0.754 [0.738, 0.766] |
| freq | 50% | 4,280 [3,596, 4,928] | 2,430 | 0.516 [0.497, 0.533] |
| allstore | 100% | 8,276 [7,056, 9,552] | 4,617 | 1.000 [1.000, 1.000] |
| session_summary | 100% | 3,686 [3,308, 4,118] | 2,910 | 0.444 [0.372, 0.543] |

Text-only accounting differs from the stored `store_tokens` field for 0 stores; all differences are listed in `summary.json`. Answerable-only distributions are separately available there. The old approximate 2.3K/3.5K context labels should not be treated as this exact rendered accounting without verifying their original definition.

## Coverage and reproducibility

- 500 stores; 113,478 item scores; 7,500 retained-set replays; 7,498 existing QA n_keep/n_canon matches.
- Missing original QA predictions for audited configurations: 2; listed in `summary.json`. Their reconstructed contexts enter structural/token analyses only, never imputed accuracy.
- Cache coverage: `{"ds_applied_channels": 54227, "ds_fallback_channels": 4, "ds_requested_channels": 54231, "invalid_sidecar_shadowed_channels": 12, "m27_final_channels": 226956, "partial_band_items": 48308}`.
- All input directory name/size inventories were unchanged across the run. `input_hashes.jsonl.gz` records SHA256 for every file actually read; summary records the ledger hash, per-directory read hash, original-source hashes, environment and source commit.
- `structural_examples.json` contains the first fixed lexicographic examples for each safe-first store-only survival category, with IDs and basis IDs only. They are not manually selected semantic cases.
- Validation includes the mutual-backing counterexample, empty/all/some/none basis categories, stable lexical ordering, exact cache prompt hashes, explicit current-glob score replay, and all canonical retained-set replays. The normal-channel coverage and invalid-sidecar exclusions are reported separately.

```bash
.venv/bin/python results/full_500/scripts/audit_backing_survival_v1.py --self-test
.venv/bin/python results/full_500/scripts/audit_backing_survival_v1.py
```
