# Experiment code

Historical experiment code for the paper, with its original relative paths. Set the environment variable `WP_ROOT` to the directory that holds `experiments/` and `results/` (default: the current directory) (`experiments/`, `paper_a/`, `results/full_500/scripts/`, `results/`).

- `experiments/` — runners and shared helpers (`wp_common.py`), MemRefine adapter, full-context runner, cache repair, blind-audit tools and tests.
- `results/full_500/scripts/` — QA policy (`qa_rows.py::keep_set`), session summaries, dual-score and clustered statistics, backing-survival and cache-sensitivity audits.
- `paper_a/` — figure and table generators, revision artifact and manifest builders, cross-reader robustness scripts.
- `results/**/RESULTS.md` — result notes for each analysis.

Original pipeline scripts: [fact extraction and consolidation](experiments/run_full_extraction.py), [500-store construction](results/full_500/scripts/build_500_stores.py), and [B2 recoverability probing](results/full_500/scripts/probe_500_b2.py).

API keys are read from environment variables (`MINIMAX_API_KEY`, `MINIMAX_API_KEY_2`, `ARK_API_KEY`); none are stored here.

Not included: the LongMemEval-S data file (`data/longmemeval_s_cleaned.json`, 265 MB, above GitHub's per-file limit; SHA-256 in the paper's Appendix D), frozen stores, QA rows, and raw API caches.
