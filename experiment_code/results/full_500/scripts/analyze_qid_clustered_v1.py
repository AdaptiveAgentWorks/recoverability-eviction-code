"""Paper A ST-01: qid-clustered reanalysis of the frozen LongMemEval run.

Multi-seed methods are first reduced to one expected-seed score per qid.  All
confidence intervals then resample qids, never individual seed rows.  The
script is local-only and loads evaluation artifacts, not method inputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PRED = REPO / "results/full_500/qa_rows/qa_predictions.jsonl"
FC_PRED = REPO / "results/qa_switch_deepseek/predictions.jsonl"
META_CSV = REPO / "results/high_low_split/final/clean25_operand6_merged/question_frequency_table.csv"
OUT = REPO / "results/full_500/stats_qid_clustered_v1"
B = 10_000
BOOTSTRAP_SEED = 20260813


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = [json.loads(line) for line in PRED.open() if line.strip()]
    first: dict[tuple[str, str, float, int], dict[str, Any]] = {}
    duplicate_keys = []
    for row in raw:
        key = (row["question_id"], row["mode"], float(row["budget"]), int(row["seed"]))
        if key in first:
            duplicate_keys.append(key)
        else:
            first[key] = row
    rows = list(first.values())
    return rows, {
        "n_raw": len(raw),
        "n_deduplicated": len(rows),
        "n_duplicate_rows": len(duplicate_keys),
        "duplicate_keys": [list(key) for key in duplicate_keys],
    }


def percentile_ci(values: list[float]) -> list[float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def qid_bootstrap(values: dict[str, float], rng: random.Random) -> tuple[float, list[float]]:
    qids = sorted(values)
    point = float(np.mean([values[qid] for qid in qids]))
    boot = []
    for _ in range(B):
        sample = [qids[rng.randrange(len(qids))] for _ in qids]
        boot.append(float(np.mean([values[qid] for qid in sample])))
    return point, percentile_ci(boot)


def paired_bootstrap(
    left: dict[str, float], right: dict[str, float], rng: random.Random
) -> tuple[float, list[float], dict[str, int]]:
    qids = sorted(set(left) & set(right))
    deltas = {qid: left[qid] - right[qid] for qid in qids}
    point = float(np.mean(list(deltas.values())))
    boot = []
    for _ in range(B):
        sample = [qids[rng.randrange(len(qids))] for _ in qids]
        boot.append(float(np.mean([deltas[qid] for qid in sample])))
    signs = Counter("positive" if value > 0 else "negative" if value < 0 else "tie" for value in deltas.values())
    return point, percentile_ci(boot), dict(signs)


def evidence_ratio_bootstrap(
    values: dict[str, tuple[float, int]], rng: random.Random
) -> tuple[float, list[float]]:
    qids = sorted(values)

    def ratio(sample: list[str]) -> float:
        hit = sum(values[qid][0] for qid in sample)
        total = sum(values[qid][1] for qid in sample)
        return hit / total if total else float("nan")

    point = ratio(qids)
    boot = []
    for _ in range(B):
        sample = [qids[rng.randrange(len(qids))] for _ in qids]
        value = ratio(sample)
        if not math.isnan(value):
            boot.append(value)
    return point, percentile_ci(boot)


def stratified_excess_did(
    method: dict[str, float],
    random_scores: dict[str, float],
    split: dict[str, str],
    rng: random.Random,
) -> tuple[float, list[float], dict[str, int]]:
    common = set(method) & set(random_scores)
    lows = sorted(qid for qid in common if split.get(qid) == "low")
    highs = sorted(qid for qid in common if split.get(qid) == "high")

    # Algebraically identical to the preregistered FC-relative excess-DiD:
    # [(FC-M)_L-(FC-M)_H] - [(FC-R)_L-(FC-R)_H].
    def statistic(low_sample: list[str], high_sample: list[str]) -> float:
        low = np.mean([random_scores[qid] - method[qid] for qid in low_sample])
        high = np.mean([random_scores[qid] - method[qid] for qid in high_sample])
        return float(low - high)

    point = statistic(lows, highs)
    boot = []
    for _ in range(B):
        low_sample = [lows[rng.randrange(len(lows))] for _ in lows]
        high_sample = [highs[rng.randrange(len(highs))] for _ in highs]
        boot.append(statistic(low_sample, high_sample))
    return point, percentile_ci(boot), {"n_low": len(lows), "n_high": len(highs)}


def expected_seed_scores(
    rows: list[dict[str, Any]], mode: str, budget: float, field: str
) -> tuple[dict[str, float], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["mode"] == mode and abs(float(row["budget"]) - budget) < 1e-9 and not row["is_abstention"]:
            grouped[row["question_id"]].append(row)
    expected = {qid: float(np.mean([float(row[field]) for row in values])) for qid, values in grouped.items()}
    seed_counts = Counter(len(values) for values in grouped.values())
    incomplete = sorted(qid for qid, values in grouped.items() if mode in {"safe_first", "random"} and len(values) != 3)
    return expected, {
        "n_questions": len(grouped),
        "n_runs": sum(len(values) for values in grouped.values()),
        "seed_count_distribution": {str(key): value for key, value in sorted(seed_counts.items())},
        "incomplete_seed_qids": incomplete,
    }


def expected_survival(
    rows: list[dict[str, Any]], mode: str, budget: float
) -> dict[str, tuple[float, int]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["mode"] == mode and abs(float(row["budget"]) - budget) < 1e-9 and not row["is_abstention"]:
            grouped[row["question_id"]].append(row)
    result = {}
    for qid, values in grouped.items():
        totals = {int(row["surv_tot"]) for row in values}
        if len(totals) != 1:
            raise ValueError(f"surv_tot changes across seeds: {qid}")
        result[qid] = (float(np.mean([float(row["surv"]) for row in values])), totals.pop())
    return result


def seed_aggregate(rows: list[dict[str, Any]], mode: str, budget: float) -> dict[str, float]:
    by_seed: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if row["mode"] == mode and abs(float(row["budget"]) - budget) < 1e-9 and not row["is_abstention"]:
            by_seed[int(row["seed"])].append(float(row["judge"]))
    return {str(seed): float(np.mean(values)) for seed, values in sorted(by_seed.items())}


def main() -> None:
    rows, dedup = load_rows()
    meta = {row["question_id"]: row for row in csv.DictReader(META_CSV.open())}
    split = {qid: row["split_label"] for qid, row in meta.items()}
    rng = random.Random(BOOTSTRAP_SEED)
    methods: dict[str, Any] = {}
    score_cache: dict[tuple[str, float], dict[str, float]] = {}

    configurations = [
        ("safe_first", 0.75),
        ("safe_first", 0.50),
        ("random", 0.75),
        ("random", 0.50),
        ("freq", 0.75),
        ("freq", 0.50),
        ("bm25", 0.75),
        ("bm25", 0.50),
        ("session_summary", 1.0),
        ("allstore", 1.0),
    ]
    for mode, budget in configurations:
        scores, coverage = expected_seed_scores(rows, mode, budget, "judge")
        score_cache[(mode, budget)] = scores
        point, ci = qid_bootstrap(scores, rng)
        survival = expected_survival(rows, mode, budget)
        surv_point, surv_ci = evidence_ratio_bootstrap(survival, rng)
        methods[f"{mode}@{budget}"] = {
            "accuracy_expected_seed": point,
            "accuracy_qid_bootstrap_ci95": ci,
            "essential_survival_expected_seed": surv_point,
            "essential_survival_qid_bootstrap_ci95": surv_ci,
            **coverage,
            "seed_aggregate_accuracy": seed_aggregate(rows, mode, budget),
        }

    paired = {}
    aligned_reversals = 0
    for budget in (0.75, 0.50):
        left = score_cache[("safe_first", budget)]
        right = score_cache[("random", budget)]
        complete = sorted(
            set(left)
            & set(right)
            - set(methods[f"safe_first@{budget}"]["incomplete_seed_qids"])
            - set(methods[f"random@{budget}"]["incomplete_seed_qids"])
        )
        point, ci, signs = paired_bootstrap(
            {qid: left[qid] for qid in complete},
            {qid: right[qid] for qid in complete},
            rng,
        )
        sf_seed = methods[f"safe_first@{budget}"]["seed_aggregate_accuracy"]
        rd_seed = methods[f"random@{budget}"]["seed_aggregate_accuracy"]
        aligned = {
            seed: sf_seed[seed] - rd_seed[seed]
            for seed in sorted(set(sf_seed) & set(rd_seed))
        }
        aligned_reversals += sum(value < 0 for value in aligned.values())
        paired[str(budget)] = {
            "safe_first_minus_random": point,
            "paired_qid_bootstrap_ci95": ci,
            "n_questions_complete_pair": len(complete),
            "qid_delta_signs": signs,
            "aligned_seed_differences": aligned,
        }

    excess = {}
    for mode in ("freq", "safe_first"):
        for budget in (0.75, 0.50):
            random_scores = score_cache[("random", budget)]
            incomplete = set(methods[f"random@{budget}"]["incomplete_seed_qids"])
            method_scores = score_cache[(mode, budget)]
            method_scores = {qid: value for qid, value in method_scores.items() if qid not in incomplete}
            random_scores = {qid: value for qid, value in random_scores.items() if qid not in incomplete}
            point, ci, ns = stratified_excess_did(method_scores, random_scores, split, rng)
            excess[f"{mode}@{budget}"] = {
                "excess_did": point,
                "stratified_qid_bootstrap_ci95": ci,
                **ns,
            }

    output = {
        "analysis_id": "paper-a-st01-qid-clustered-v1",
        "bootstrap": {"replicates": B, "seed": BOOTSTRAP_SEED, "unit": "question_id"},
        "expected_seed_rule": "mean judge label within qid before qid resampling",
        "paired_complete_case_rule": "safe_first and random both require all three seeds",
        "inputs": {
            "qa_predictions": str(PRED.relative_to(REPO)),
            "qa_predictions_sha256": sha256_file(PRED),
            "fc_predictions_sha256": sha256_file(FC_PRED),
            "frequency_meta_sha256": sha256_file(META_CSV),
        },
        "deduplication": dedup,
        "methods": methods,
        "safe_first_vs_random": paired,
        "aligned_seed_reversals": {"n_reversal": aligned_reversals, "n_comparisons": 6},
        "excess_did": excess,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# Paper A ST-01：qid-clustered statistical freeze",
        "",
        "> 多 seed 方法先在每个 qid 内求 expected-seed score，再以 qid bootstrap；不把 seed rows 当独立问题。",
        "",
        f"- Bootstrap：B={B:,}，seed={BOOTSTRAP_SEED}；",
        f"- 输入：`{PRED.relative_to(REPO)}`，SHA256 `{sha256_file(PRED)}`；",
        f"- 去重：raw={dedup['n_raw']}，deduplicated={dedup['n_deduplicated']}，duplicate rows={dedup['n_duplicate_rows']}；",
        "- random@50 有 1 个 qid 缺 1 个 seed；method row 报实际 coverage，paired comparison 使用 469 个三 seed 完整 qids。",
        "",
        "## 主方法与 baselines",
        "",
        "| condition | expected-seed accuracy [qid-bootstrap 95% CI] | questions / runs | essential survival [95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for mode, budget in configurations:
        item = methods[f"{mode}@{budget}"]
        lines.append(
            f"| {mode}@{budget:g} | {item['accuracy_expected_seed']:.3f} "
            f"[{item['accuracy_qid_bootstrap_ci95'][0]:.3f}, {item['accuracy_qid_bootstrap_ci95'][1]:.3f}] | "
            f"{item['n_questions']} / {item['n_runs']} | {item['essential_survival_expected_seed']:.3f} "
            f"[{item['essential_survival_qid_bootstrap_ci95'][0]:.3f}, {item['essential_survival_qid_bootstrap_ci95'][1]:.3f}] |"
        )
    lines.extend(["", "## Safe-first vs random（paired qid bootstrap）", ""])
    for budget in (0.75, 0.50):
        item = paired[str(budget)]
        lines.append(
            f"- @{budget:g}: Δ={item['safe_first_minus_random']:+.3f} "
            f"[{item['paired_qid_bootstrap_ci95'][0]:+.3f}, {item['paired_qid_bootstrap_ci95'][1]:+.3f}], "
            f"n_questions={item['n_questions_complete_pair']}, qid signs={item['qid_delta_signs']}."
        )
    lines.append(f"- Aligned seed aggregate reversals：{aligned_reversals}/6。")
    lines.extend(["", "## Excess-DiD（stratified qid bootstrap）", ""])
    for key, item in excess.items():
        lines.append(
            f"- {key}: {item['excess_did']:+.3f} "
            f"[{item['stratified_qid_bootstrap_ci95'][0]:+.3f}, {item['stratified_qid_bootstrap_ci95'][1]:+.3f}], "
            f"n_low={item['n_low']}, n_high={item['n_high']}."
        )
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
