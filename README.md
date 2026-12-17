# Recoverability-Guided Eviction for Agent Memory under Unknown Future Queries

Code and aggregate results for the manuscript of the same title, submitted to
*Engineering Applications of Artificial Intelligence*.

The paper studies which entries a conversational assistant should delete when its memory
has a fixed number of slots and the next question is unknown. The proposed policy,
*safe-first*, uses a language model to judge whether each entry can be recovered from the
other entries or from general knowledge, and deletes entries judged fully recoverable first.

## Contents

| Path | Contents |
|---|---|
| `experiment_code/experiments/` | Fact extraction and consolidation, baselines (MemRefine adapter, full context), cache repair, blind-audit tools and their tests |
| `experiment_code/results/full_500/scripts/` | Store construction, recoverability probing, question answering, session summaries, statistics and audits |
| `experiment_code/paper_a/` | Table and figure generators, manifest builders, cross-reader robustness scripts |
| `experiment_code/results/**/RESULTS.md` | Notes for each analysis |
| `evidence/` | Frozen aggregate outputs: `analysis.json` (main scores and paired bootstrap intervals), `sf_vs_freq_v1.json` (safe-first versus frequency by mention group), `figure_values.csv` (all plotted estimates and interval endpoints), and the audit summaries |
| `scripts/` | Figure scripts for Figures 3 and 4 and the statistics replay script |
| `probe_templates.json` | First-pass recoverability probe templates |
| `figures/` | Figures 3 and 4 as used in the manuscript |

## Data

The experiments use the cleaned short-history split of LongMemEval (LongMemEval-S),
available from <https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned>.
The file is not redistributed here. Its file name and SHA-256 checksum are given in
Appendix D of the manuscript.

## Running the code

Python 3.10 or later. The pipeline scripts call hosted language models and read API keys
from environment variables (`MINIMAX_API_KEY`, `MINIMAX_API_KEY_2`, `ARK_API_KEY`).
No keys are stored in this repository. Running them incurs API costs.

Set `WP_ROOT` to the working directory that contains `experiments/` and `results/`:

```sh
export WP_ROOT=/path/to/workdir
```

The figure scripts need only Matplotlib and NumPy and read from `evidence/`:

```sh
python -X utf8 scripts/gen_fig_budget_frontier.py
python -X utf8 scripts/gen_fig_selective_harm.py
```

## What is not included

- The LongMemEval-S data file (see Data).
- Question-level predictions, constructed memory stores and raw model-response caches.
  The paired bootstrap intervals reported in the manuscript are stored in `evidence/`,
  but recomputing them from scratch requires the question-level predictions.
  `scripts/replay_results.py` documents that procedure.
- The module `run_high_low_split.py` imported by the store-construction, probing and
  summary scripts is part of the original project and is not included.
