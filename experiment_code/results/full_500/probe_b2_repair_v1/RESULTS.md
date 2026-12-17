# B2 cache repair v1

Offline engineering correction; no model calls. Original stores, caches, scores and paper artifacts are unchanged.

Required-channel errors: **8** across **6 quarantined stores**. 494/500 stores are eligible for the structural replay. No usable complete score map was emitted.

The exact-address loader recovers 6 score differences, of which 6 belong to known invalid-sidecar items. Four previously reported sidecar missing-DS cases and original provider-refused items remain explicit errors; no first-pass partial fallback is allowed.

Historical DS files contain only `v`: their model, prompt, temperature and response identity remain unauthenticated. Parse/coverage completeness does not certify those historical judgments. A separate strict future-envelope validator is provided; no metadata was fabricated for legacy responses.

| Policy / budget | Complete-store runs | Changed retained sets | Changed qids | Membership symmetric-difference sum |
|---|---:|---:|---:|---:|
| safe_first@0.75 | 1482 | 15 | 5 | 144 |
| safe_first@0.5 | 1482 | 15 | 5 | 432 |
| random@0.75 | 1482 | 0 | 0 | 0 |
| random@0.5 | 1482 | 0 | 0 | 0 |
| freq@0.75 | 1482 | 0 | 0 | 0 |
| freq@0.5 | 1482 | 0 | 0 | 0 |

All impact comparisons use the original pure `keep_set`, with identical stores/budgets/seeds and only the score input changed. Random and frequency are invariant negative controls. Changed-context QA accuracy is neither computed nor reused.

`errors.jsonl` contains every unresolved channel; `store_status.json` identifies whole-store quarantine; `item_diagnostics.jsonl.gz` explicitly marks item/store completeness and is not a production score map. `retained_set_impact.jsonl.gz` provides added/removed item IDs and hashes. `input_hashes.jsonl.gz` binds every actual source read, including sidecar bytes inventoried without parsing as verdicts.

Validation: legacy order dependence reproduced before implementation; repaired validity/order/metadata/enum/missing-channel/envelope fixtures pass; every original read file is SHA256-checked again after processing; source inventories are unchanged. **The original .767 vs .80 probe agreement gate remains Fail.** Engineering acceptance does not make this incomplete experiment pass.

```bash
PYTHONPYCACHEPREFIX=/private/tmp/wellpacked-b2-repair-pycache .venv/bin/python experiments/test_b2_cache_repair_v1.py
PYTHONPYCACHEPREFIX=/private/tmp/wellpacked-b2-repair-pycache .venv/bin/python experiments/b2_cache_repair_v1.py
```
