#!/usr/bin/env python3
"""Analyze the preregistered Paper A cross-reader robustness experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results/paper_a_cross_reader_v1_full"
BOOTSTRAP_SEED = 20260813
N_BOOTSTRAP = 10_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(item.read_text()) for item in sorted((path / "rows").glob("*.json"))]


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_bootstrap(differences: list[float], rng: random.Random) -> tuple[float, float]:
    n = len(differences)
    samples = [
        mean(differences[rng.randrange(n)] for _ in range(n))
        for _ in range(N_BOOTSTRAP)
    ]
    return percentile(samples, 0.025), percentile(samples, 0.975)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    manifest = json.loads((input_dir / "manifest.json").read_text())
    status = json.loads((input_dir / "status.json").read_text())
    sample = json.loads((ROOT / "paper_a/cross_reader_sample_v1.json").read_text())
    qids = sample["question_ids"]
    rows = load_rows(input_dir)
    errors = list((input_dir / "errors").glob("*.json")) if (input_dir / "errors").exists() else []
    if status["status"] != "RUN_COMPLETE" or len(rows) != 1400 or errors:
        raise SystemExit(
            f"Incomplete input: status={status['status']} rows={len(rows)} errors={len(errors)}"
        )

    by_key: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    for row in rows:
        config = row["config"]
        by_key[(config["question_id"], config["mode"], float(config["budget"]))].append(
            float(bool(row["judge"]))
        )

    expected_seed: dict[tuple[str, str, float], float] = {}
    for key, values in by_key.items():
        expected_n = 3 if key[1] in {"safe_first", "random"} else 1
        if len(values) != expected_n:
            raise SystemExit(f"Seed coverage mismatch for {key}: {len(values)} vs {expected_n}")
        expected_seed[key] = mean(values)

    reused = json.loads((input_dir / "full_context_reused.json").read_text())
    fc_rows = reused["rows"]
    if len(fc_rows) != 100 or {row["question_id"] for row in fc_rows} != set(qids):
        raise SystemExit("Full-context coverage mismatch")
    full_context = mean(float(bool(row["label"])) for row in fc_rows)
    no_memory = mean(expected_seed[(qid, "none", 0.0)] for qid in qids)
    allstore = mean(expected_seed[(qid, "allstore", 1.0)] for qid in qids)
    capability_pass = full_context >= 0.65 and no_memory <= 0.15 and full_context - no_memory >= 0.50

    rng = random.Random(BOOTSTRAP_SEED)
    policy: dict[str, Any] = {}
    point_signs = []
    significant_positive = False
    for budget in (0.75, 0.50):
        safe = [expected_seed[(qid, "safe_first", budget)] for qid in qids]
        random_values = [expected_seed[(qid, "random", budget)] for qid in qids]
        differences = [a - b for a, b in zip(safe, random_values)]
        ci_low, ci_high = paired_bootstrap(differences, rng)
        point = mean(differences)
        point_signs.append(point > 0)
        significant_positive = significant_positive or ci_low > 0
        policy[str(budget)] = {
            "safe_first_accuracy": mean(safe),
            "random_accuracy": mean(random_values),
            "paired_difference": point,
            "ci95": [ci_low, ci_high],
            "n_questions": len(qids),
            "n_runs_each_method": len(qids) * 3,
        }

    if not capability_pass:
        decision = "READER_CAPABILITY_FAIL"
    elif all(point_signs) and significant_positive:
        decision = "SUPPORTIVE"
    elif all(point_signs):
        decision = "INCONCLUSIVE"
    else:
        decision = "CONTRADICTORY"

    output = {
        "analysis_version": "paper_a_cross_reader_analysis_v1",
        "decision": decision,
        "capability_gate": {
            "pass": capability_pass,
            "full_context_accuracy": full_context,
            "no_memory_accuracy": no_memory,
            "gap": full_context - no_memory,
            "allstore_accuracy": allstore,
            "thresholds": {
                "full_context_min": 0.65,
                "no_memory_max": 0.15,
                "gap_min": 0.50,
            },
        },
        "policy": policy,
        "bootstrap": {
            "unit": "question_id after within-question three-seed averaging",
            "replicates": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "interval": "percentile_95",
        },
        "coverage": {
            "sample_qids": len(qids),
            "new_rows": len(rows),
            "reused_full_context_rows": len(fc_rows),
            "unresolved_errors": len(errors),
        },
        "input_fingerprint": manifest["fingerprint"],
        "input_status_sha256": hashlib.sha256((input_dir / "status.json").read_bytes()).hexdigest(),
    }
    rendered = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    (input_dir / "analysis.json").write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
