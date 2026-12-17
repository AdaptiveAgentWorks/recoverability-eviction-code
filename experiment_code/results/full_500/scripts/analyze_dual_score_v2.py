"""REV-01: offline dual-score correction of the frozen Paper A matrix.

No runner, API client, or model call is imported. The pure v1 analysis supplies
the original bootstrap functions, configuration ordering, and RNG contract.
New paired diagnostics use a separate stream after original statistics finish.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve()
V1_SCRIPT = HERE.with_name("analyze_qid_clustered_v1.py")
spec = importlib.util.spec_from_file_location("paper_a_clustered_v1", V1_SCRIPT)
assert spec is not None and spec.loader is not None
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
OUT = REPO / "results/full_500/stats_dual_score_v2"
V1_RESULT = REPO / "results/full_500/stats_qid_clustered_v1/analysis.json"
PLAN = REPO / "paper_a/REVISION_PLAN_2026-09-08.md"
CONFIGURATIONS = [
    ("safe_first", 0.75), ("safe_first", 0.50),
    ("random", 0.75), ("random", 0.50),
    ("freq", 0.75), ("freq", 0.50),
    ("bm25", 0.75), ("bm25", 0.50),
    ("session_summary", 1.0), ("allstore", 1.0),
]
SCORE_FIELDS = {"co_check": "label", "judge_only": "judge"}
DIAGNOSTIC_SEED = 20260908


def key(row: dict[str, Any]) -> tuple[str, str, float, int]:
    return (row["question_id"], row["mode"], float(row["budget"]), int(row["seed"]))


def expected_seeds(mode: str) -> set[int]:
    return {0, 1, 2} if mode in {"safe_first", "random"} else {0}


def grouped_rows(rows: list[dict], mode: str, budget: float) -> dict[str, dict[int, dict]]:
    grouped: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in rows:
        if row["mode"] == mode and abs(float(row["budget"]) - budget) < 1e-9 and not row["is_abstention"]:
            grouped[row["question_id"]][int(row["seed"])] = row
    return dict(grouped)


def complete_scores(rows: list[dict], mode: str, budget: float, field: str) -> dict[str, float]:
    required = expected_seeds(mode)
    return {
        qid: float(np.mean([float(by_seed[seed][field]) for seed in sorted(required)]))
        for qid, by_seed in grouped_rows(rows, mode, budget).items()
        if set(by_seed) == required
    }


def seed_aggregate(rows: list[dict], mode: str, budget: float, field: str) -> dict[str, float]:
    by_seed: dict[int, list[float]] = defaultdict(list)
    for by_qid in grouped_rows(rows, mode, budget).values():
        for seed, row in by_qid.items():
            by_seed[seed].append(float(row[field]))
    return {str(seed): float(np.mean(values)) for seed, values in sorted(by_seed.items())}


def score_consistency(raw: list[dict]) -> dict[str, Any]:
    mismatches = []
    types = []
    for i, row in enumerate(raw):
        if (type(row.get("judge")) is not bool or type(row.get("label")) is not bool
                or (row.get("contains_gold") is not None and type(row.get("contains_gold")) is not bool)
                or "contains_gold" not in row):
            types.append(i + 1)
        if row.get("label") != (bool(row.get("judge")) and row.get("contains_gold") is not False):
            mismatches.append(i + 1)
    if types or mismatches:
        raise ValueError(f"Invalid scoring rows: types={types}, mismatches={mismatches}")
    return {
        "passed": True, "n_raw_rows_checked": len(raw), "n_mismatches": 0,
        "judge_true_contains_gold_false": sum(row["judge"] and row["contains_gold"] is False for row in raw),
        "contains_gold_not_applied": sum(row["contains_gold"] is None for row in raw),
        "definition": "label == (bool(judge) and contains_gold is not False)",
        "limitation": "Validates saved labels, not semantic correctness. Short-reference literal matching can reject valid paraphrases; no independent rejudging occurs.",
    }


def pair_record(left: dict[str, float], right: dict[str, float], rng: random.Random) -> dict:
    qids = sorted(set(left) & set(right))
    if not qids:
        raise ValueError("Empty paired comparison")
    point, ci, signs = v1.paired_bootstrap(left, right, rng)
    return {
        "left_mean": float(np.mean([left[q] for q in qids])),
        "right_mean": float(np.mean([right[q] for q in qids])),
        "left_minus_right": point, "paired_qid_bootstrap_ci95": ci,
        "n_questions_complete_pair": len(qids), "qid_delta_signs": signs,
        "paired_qids_sha256": hashlib.sha256(("\n".join(qids) + "\n").encode()).hexdigest(),
        "excluded_left_only_qids": sorted(set(left) - set(right)),
        "excluded_right_only_qids": sorted(set(right) - set(left)),
    }


def aligned_seeds(rows: list[dict], budget: float, field: str, complete: list[str]) -> dict:
    left = grouped_rows(rows, "safe_first", budget)
    right = grouped_rows(rows, "random", budget)
    result = {}
    for seed in (0, 1, 2):
        lmean = float(np.mean([float(left[qid][seed][field]) for qid in complete]))
        rmean = float(np.mean([float(right[qid][seed][field]) for qid in complete]))
        result[str(seed)] = {
            "safe_first_mean": lmean, "random_mean": rmean,
            "safe_first_minus_random": lmean - rmean,
            "n_questions": len(complete),
        }
    return result


def original_statistics(rows: list[dict], split: dict[str, str], field: str) -> dict:
    """Same bootstrap order and random draws as v1; additions consume no RNG."""
    rng = random.Random(v1.BOOTSTRAP_SEED)
    methods, cache = {}, {}
    for mode, budget in CONFIGURATIONS:
        scores, coverage = v1.expected_seed_scores(rows, mode, budget, field)
        cache[(mode, budget)] = scores
        point, ci = v1.qid_bootstrap(scores, rng)
        survival = v1.expected_survival(rows, mode, budget)
        sp, sci = v1.evidence_ratio_bootstrap(survival, rng)
        methods[f"{mode}@{budget}"] = {
            "accuracy_expected_seed": point, "accuracy_qid_bootstrap_ci95": ci,
            "essential_survival_expected_seed": sp,
            "essential_survival_qid_bootstrap_ci95": sci, **coverage,
            "seed_aggregate_accuracy": seed_aggregate(rows, mode, budget, field),
        }
    paired = {}
    legacy_reversals, aligned_reversals = 0, 0
    for budget in (0.75, 0.50):
        left = complete_scores(rows, "safe_first", budget, field)
        right = complete_scores(rows, "random", budget, field)
        complete = sorted(set(left) & set(right))
        p = pair_record(left, right, rng)
        sf_seed = methods[f"safe_first@{budget}"]["seed_aggregate_accuracy"]
        rd_seed = methods[f"random@{budget}"]["seed_aggregate_accuracy"]
        legacy = {seed: sf_seed[seed] - rd_seed[seed] for seed in sorted(set(sf_seed) & set(rd_seed))}
        aligned = aligned_seeds(rows, budget, field, complete)
        aligned_diffs = {seed: value["safe_first_minus_random"] for seed, value in aligned.items()}
        legacy_reversals += sum(value < 0 for value in legacy.values())
        aligned_reversals += sum(value < 0 for value in aligned_diffs.values())
        paired[str(budget)] = {
            **p, "safe_first_minus_random": p["left_minus_right"],
            "left_method": "safe_first", "right_method": "random",
            "legacy_unaligned_seed_differences": legacy,
            "legacy_seed_comparison_warning": "v1 subtracted independent per-seed aggregates; @50 these did not share qid coverage. Retained for replay only.",
            "aligned_seed_differences": aligned_diffs,
            "aligned_seed_comparisons": aligned,
            "aligned_seed_rule": "All six method/seed rows use the identical complete-pair qid set.",
        }
    excess = {}
    for mode in ("freq", "safe_first"):
        for budget in (0.75, 0.50):
            method = complete_scores(rows, mode, budget, field)
            control = complete_scores(rows, "random", budget, field)
            point, ci, ns = v1.stratified_excess_did(method, control, split, rng)
            excess[f"{mode}@{budget}"] = {
                "excess_did": point, "stratified_qid_bootstrap_ci95": ci, **ns,
            }
    return {
        "methods": methods, "safe_first_vs_random": paired, "excess_did": excess,
        "aligned_seed_reversals": {"n_reversal": aligned_reversals, "n_comparisons": 6},
        "legacy_unaligned_seed_reversals": {"n_reversal": legacy_reversals, "n_comparisons": 6},
    }


def add_diagnostics(result: dict, rows: list[dict], split: dict[str, str], field: str) -> None:
    rng = random.Random(DIAGNOSTIC_SEED)
    grouped = {}
    for mode in ("freq", "safe_first"):
        for budget in (0.75, 0.50):
            left = complete_scores(rows, mode, budget, field)
            right = complete_scores(rows, "random", budget, field)
            group_results = {}
            for group in ("low", "high"):
                lgroup = {q: x for q, x in left.items() if split.get(q) == group}
                rgroup = {q: x for q, x in right.items() if split.get(q) == group}
                group_results[group] = {
                    **pair_record(lgroup, rgroup, rng),
                    "left_method": mode, "right_method": "random", "split_group": group,
                    "analysis_status": "post-hoc diagnostic; no multiplicity adjustment",
                }
            grouped[f"{mode}@{budget}"] = group_results
            reconstructed = group_results["high"]["left_minus_right"] - group_results["low"]["left_minus_right"]
            assert abs(reconstructed - result["excess_did"][f"{mode}@{budget}"]["excess_did"]) < 1e-12
    result["paired_group_changes"] = grouped
    result["frequency_vs_random_by_group"] = {str(b): grouped[f"freq@{b}"] for b in (0.75, 0.50)}
    left = complete_scores(rows, "session_summary", 1.0, field)
    right = complete_scores(rows, "safe_first", 0.75, field)
    result["session_summary_vs_safe_first_75"] = {
        **pair_record(left, right, rng),
        "left_method": "session_summary@1.0", "right_method": "safe_first@0.75",
        "analysis_status": "post-hoc descriptive contrast; no multiplicity adjustment or equivalence test",
        "protocol_warning": "Representation and realized budgets differ. This is not an equal-budget policy comparison or a superiority/equivalence claim.",
    }


def replay_v1(judge: dict) -> dict:
    frozen = json.loads(V1_RESULT.read_text())
    checked = 0
    for section in ("methods", "excess_did"):
        assert judge[section] == frozen[section], f"v1 mismatch: {section}"
        checked += len(frozen[section])
    for budget, old in frozen["safe_first_vs_random"].items():
        for name, value in old.items():
            new_name = "legacy_unaligned_seed_differences" if name == "aligned_seed_differences" else name
            assert judge["safe_first_vs_random"][budget][new_name] == value, f"v1 mismatch: {budget}/{name}"
            checked += 1
    assert judge["legacy_unaligned_seed_reversals"] == frozen["aligned_seed_reversals"]
    return {"passed": True, "comparison": "exact Python equality of all original statistical fields", "n_objects_or_fields_checked": checked + 1,
            "alignment_correction": "The v1 aligned_seed_differences values replay exactly under legacy_unaligned_seed_differences; new aligned values use common complete qids."}


def fixtures() -> dict:
    """Known alternatives/nulls and missing-seed exclusion, no saved data."""
    results = {}
    right = {f"q{i:03}": 0.0 for i in range(40)}
    positive = {q: 1.0 for q in right}
    results["known_positive"] = pair_record(positive, right, random.Random(1))
    assert results["known_positive"]["paired_qid_bootstrap_ci95"] == [1.0, 1.0]
    balanced = {q: float(i % 2) for i, q in enumerate(right)}
    inverse = {q: 1.0 - value for q, value in balanced.items()}
    results["known_null"] = pair_record(balanced, inverse, random.Random(2))
    assert results["known_null"]["left_minus_right"] == 0.0
    assert results["known_null"]["paired_qid_bootstrap_ci95"][0] < 0 < results["known_null"]["paired_qid_bootstrap_ci95"][1]
    split = {q: "low" if i < 20 else "high" for i, q in enumerate(right)}
    method = {q: float(split[q] == "high") for q in right}
    point, ci, ns = v1.stratified_excess_did(method, right, split, random.Random(3))
    assert point == 1.0 and ci == [1.0, 1.0]
    results["known_group_difference"] = {"excess_did": point, "ci95": ci, **ns}
    tiny = []
    for mode in ("safe_first", "random"):
        for qid in ("complete", "missing", "wrong_ids"):
            seeds = [0, 1, 2]
            if mode == "random" and qid == "missing":
                seeds = [1, 2]
            if mode == "random" and qid == "wrong_ids":
                seeds = [0, 1, 9]
            tiny.extend({"question_id": qid, "mode": mode, "budget": 0.5, "seed": s,
                         "is_abstention": False, "judge": True, "contains_gold": None, "label": True} for s in seeds)
    l = complete_scores(tiny, "safe_first", 0.5, "label")
    r = complete_scores(tiny, "random", 0.5, "label")
    assert set(l) & set(r) == {"complete"}
    results["missing_or_wrong_seed_excluded"] = {"passed": True, "included": sorted(set(l) & set(r)), "excluded": ["missing", "wrong_ids"]}
    truth_table = [{"judge": j, "contains_gold": c, "label": j and c is not False} for j in (True, False) for c in (True, False, None)]
    results["score_truth_table"] = score_consistency(truth_table)
    try:
        score_consistency([{"judge": True, "contains_gold": False, "label": True}])
    except ValueError:
        results["score_inconsistency_detected"] = {"passed": True}
    else:
        raise AssertionError("Scoring fixture failed to reject an inconsistent saved label")
    return {"passed": True, "checks": results}


def coverage_audit(rows: list[dict], raw: list[dict], meta: dict[str, dict]) -> dict:
    answerable = {q for q, record in meta.items() if record["split_label"] != "abstention"}
    row_answerable = {r["question_id"] for r in rows if not r["is_abstention"]}
    assert answerable == row_answerable
    summary = {}
    for mode, budget in CONFIGURATIONS:
        grouped = grouped_rows(rows, mode, budget)
        required = expected_seeds(mode)
        missing = {q: sorted(required - set(grouped.get(q, {}))) for q in sorted(answerable)
                   if set(grouped.get(q, {})) != required}
        unexpected = {q: sorted(set(v) - required) for q, v in grouped.items() if set(v) - required}
        if unexpected:
            raise ValueError(f"Unexpected seed identities: {mode}/{budget}: {unexpected}")
        summary[f"{mode}@{budget}"] = {
            "expected_seeds": sorted(required), "n_expected_questions": len(answerable),
            "n_questions_any_result": len(grouped), "n_questions_complete": len(answerable) - len(missing),
            "n_missing_rows": sum(len(x) for x in missing.values()), "missing_seeds_by_qid": missing,
            "n_success_rows": sum(len(x) for x in grouped.values()),
        }
    duplicate_diffs = []
    first = {}
    for row in raw:
        k = key(row)
        if k in first:
            changed = sorted(x for x in set(row) | set(first[k]) if row.get(x) != first[k].get(x))
            assert not set(changed) & {"judge", "label", "contains_gold", "surv", "surv_tot", "split", "is_abstention"}
            duplicate_diffs.append({"key": list(k), "changed_fields": changed, "score_and_survival_agree": True})
        else:
            first[k] = row
    return {"n_answerable_universe": len(answerable), "method_coverage": summary,
            "duplicate_consistency": duplicate_diffs,
            "missing_outcome_policy": "No imputation and no API retry. Descriptive method rows retain available-seed qid means to preserve v1; every paired/group contrast requires exact expected seeds for both methods.",
            "n_missing_answerable_rows": sum(v["n_missing_rows"] for v in summary.values()),
            "qualification": "Complete-case estimates on observed successful outcomes; the original matrix remains incomplete and is not relabeled as zero-error full coverage."}


def error_lineage_audit(rows: list[dict], coverage: dict) -> dict:
    """Historical errors may have successful retries; count missing keys once."""
    observed = {key(row) for row in rows}
    unresolved, files = {}, {}
    for path in sorted(v1.PRED.parent.glob("errors*.jsonl")):
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        n_unresolved = 0
        for row in records:
            qid = row.get("qid", row.get("question_id"))
            mode = row.get("mode", "session_summary" if path.name == "errors_ss_qa.jsonl" else None)
            budget = row.get("budget", 1.0 if mode == "session_summary" else None)
            seed = row.get("seed", 0 if mode == "session_summary" else None)
            if None in (qid, mode, budget, seed):
                raise ValueError(f"Error lineage key cannot be resolved: {path.name}: {row}")
            k = (qid, mode, float(budget), int(seed))
            if k not in observed:
                n_unresolved += 1
                item = unresolved.setdefault(k, {"key": list(k), "messages": [], "source_files": []})
                message = row.get("err", row.get("error"))
                if message not in item["messages"]:
                    item["messages"].append(message)
                if path.name not in item["source_files"]:
                    item["source_files"].append(path.name)
        files[path.name] = {"n_historical_error_records": len(records), "n_records_with_no_saved_success": n_unresolved}
    missing = set()
    for config, item in coverage["method_coverage"].items():
        mode, budget = config.split("@")
        missing.update((qid, mode, float(budget), seed) for qid, seeds in item["missing_seeds_by_qid"].items() for seed in seeds)
    assert missing <= set(unresolved), "A missing answerable outcome has no explicit error lineage"
    return {"files": files, "unresolved_unique_keys": [unresolved[k] for k in sorted(unresolved)],
            "n_error_unresolved_answerable_rows": len(missing),
            "n_error_offline_analysis": 0,
            "interpretation": "Historical error records include retries and are not independent missing outcomes. Four missing answerable outcome keys remain; complete-case statistics do not erase that failure history."}


def report(output: dict) -> str:
    lines = ["# Paper A REV-01：双口径离线修正", "", "> 2026-09-08 授权的事后统计修正与诊断；不声称新预登记，无模型调用。", "",
             "- Primary：existing `label = judge and contains_gold is not False`；secondary：`judge`。",
             "- 短参考答案的 literal-containment 副检可能拒绝正确改写；本次校验字段合同，不重新裁决语义正确性。",
             f"- 原统计 B={v1.B:,}, seed={v1.BOOTSTRAP_SEED}，保持 v1 配置与 RNG 顺序；新增诊断独立 seed={DIAGNOSTIC_SEED}。",
             "- 以 qid 为单位；先对题内 seed 平均。每个 paired contrast 仅纳入双方全部预期 seeds 的 qids。",
             "- method row 为与 v1 一致的 available-seed descriptive estimate，不能误称全矩阵零 error；缺失不填成错或对。",
             f"- {output['deduplication']['n_raw']} raw / {output['deduplication']['n_deduplicated']} unique rows；重复记录仅 hyp 不同、统计字段一致。answerable missing rows={output['coverage']['n_missing_answerable_rows']}。",
             "- FC、capability、M3 的 judge-only anchors 不放入 co-check 列，不以混合口径计算 gap。", ""]
    for metric, result in output["scores"].items():
        lines += [f"## {metric} ({'primary' if metric == 'co_check' else 'secondary'})", "",
                  "| condition | accuracy [95% CI] | qids/runs | essential survival [95% CI] |",
                  "|---|---:|---:|---:|"]
        for key_, item in result["methods"].items():
            ci = item["accuracy_qid_bootstrap_ci95"]
            sci = item["essential_survival_qid_bootstrap_ci95"]
            lines.append(f"| {key_} | {item['accuracy_expected_seed']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | {item['n_questions']}/{item['n_runs']} | {item['essential_survival_expected_seed']:.4f} [{sci[0]:.4f}, {sci[1]:.4f}] |")
        lines += ["", "### Paired safe-first − random", "",
                  "| budget | safe-first / random (same qids) | delta [95% CI] | n |",
                  "|---|---:|---:|---:|"]
        for budget, item in result["safe_first_vs_random"].items():
            ci = item["paired_qid_bootstrap_ci95"]
            lines.append(f"| {budget} | {item['left_mean']:.4f}/{item['right_mean']:.4f} | {item['left_minus_right']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {item['n_questions_complete_pair']} |")
        lines += ["", "### Excess-DiD 与同 qids 分组分解", "",
                  "Estimand = mean(method−random)_high − mean(method−random)_low；与 FC-relative excess-DiD 代数等价，FC 项抵消。", "",
                  "| condition | excess-DiD [95% CI] | low n / high n |", "|---|---:|---:|"]
        for config, item in result["excess_did"].items():
            ci = item["stratified_qid_bootstrap_ci95"]
            lines.append(f"| {config} | {item['excess_did']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {item['n_low']}/{item['n_high']} |")
        lines += ["", "以下组内 CI 为 post-hoc、不作多重比较校正；跨 0 表示未检出差异，不是等效或没有伤害。", "",
                  "| condition / group | method / random (same qids) | delta [95% CI] | n |", "|---|---:|---:|---:|"]
        for config, groups in result["paired_group_changes"].items():
            for group, item in groups.items():
                ci = item["paired_qid_bootstrap_ci95"]
                lines.append(f"| {config} / {group} | {item['left_mean']:.4f}/{item['right_mean']:.4f} | {item['left_minus_right']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {item['n_questions_complete_pair']} |")
        s = result["session_summary_vs_safe_first_75"]
        ci = s["paired_qid_bootstrap_ci95"]
        lines += ["", "### Session-summary − safe-first@75（post-hoc）", "",
                  f"同 {s['n_questions_complete_pair']} 个 complete qids：summary={s['left_mean']:.4f}, safe-first={s['right_mean']:.4f}; Δ={s['left_minus_right']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]。",
                  "表示与实际预算同时不同；不是 equal-budget policy ranking，也不是 equivalence test。", "",
                  "### Seed alignment", "", "旧 independent seed aggregates 与真正同 qids 的差值并列；全量数值见 JSON。", ""]
        for budget, item in result["safe_first_vs_random"].items():
            lines.append(f"- @{budget}: legacy={item['legacy_unaligned_seed_differences']}; aligned={item['aligned_seed_differences']}; n={item['n_questions_complete_pair']} per seed.")
        lines.append(f"- Complete-qid aligned reversals: {result['aligned_seed_reversals']['n_reversal']}/6.")
        lines.append("")
    lines += ["## 覆盖与验证", "", "| config | complete qids | missing seed(s) |", "|---|---:|---|"]
    for key_, item in output["coverage"]["method_coverage"].items():
        lines.append(f"| {key_} | {item['n_questions_complete']} | {item['missing_seeds_by_qid']} |")
    lines += ["", "- PASS: all saved score definitions; duplicates agree on score/survival; exact v1 replay.",
              "- PASS: known paired positive, balanced null, known high−low difference, missing/wrong-seed exclusion, inconsistent-label rejection.",
              "- Statistical code/input/config hashes, timestamp, environment and detailed fixture output: `analysis.json` / `validation.json`.",
              "- `historical_errors` 将 error records 与成功重试按 key 对齐；仍缺 4 个 answerable outcome keys，离线分析 n_error=0 不代表原运行 n_error=0。",
              "- Original input artifacts and v1 outputs remain unchanged."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    checks = fixtures()
    print("PASS: offline fixtures", flush=True)
    if args.self_test_only:
        print(json.dumps(checks, indent=2))
        return
    raw = [json.loads(line) for line in v1.PRED.read_text().splitlines() if line.strip()]
    validation = {"fixtures": checks, "score_consistency": score_consistency(raw)}
    rows, dedup = v1.load_rows()
    with v1.META_CSV.open() as f:
        meta = {r["question_id"]: r for r in csv.DictReader(f)}
    split = {qid: r["split_label"] for qid, r in meta.items()}
    coverage = coverage_audit(rows, raw, meta)
    historical_errors = error_lineage_audit(rows, coverage)
    scores = {}
    # Match random draws between scores and preserve v1 replay without side effects.
    for metric, field in SCORE_FIELDS.items():
        print(f"Calculating {metric}: v1 statistics", flush=True)
        scores[metric] = original_statistics(rows, split, field)
        if metric == "judge_only":
            validation["v1_replay"] = replay_v1(scores[metric])
            print("PASS: exact v1 judge-only replay", flush=True)
        print(f"Calculating {metric}: post-hoc paired diagnostics", flush=True)
        add_diagnostics(scores[metric], rows, split, field)
    config = {"replicates": v1.B, "seed": v1.BOOTSTRAP_SEED,
              "diagnostic_seed": DIAGNOSTIC_SEED, "unit": "question_id",
              "configurations": CONFIGURATIONS, "scores": SCORE_FIELDS,
              "paired_seed_rule": "exact {0,1,2} for safe_first/random and {0} otherwise"}
    sources = {"qa_predictions": v1.PRED, "frequency_metadata": v1.META_CSV,
               "v1_analysis_code": V1_SCRIPT, "v1_analysis": V1_RESULT,
               "baseline_plan": REPO / "WellPacked_Baseline_Plan.md",
               "revision_contract": PLAN, "analysis_code": HERE,
               "fc_predictions_lineage_only": v1.FC_PRED}
    sources.update({f"error_lineage_{p.stem}": p for p in sorted(v1.PRED.parent.glob("errors*.jsonl"))})
    output = {
        "analysis_id": "paper-a-rev01-dual-score-v2", "primary_metric": "co_check",
        "secondary_metric": "judge_only", "analysis_status": "post-experiment scoring correction and diagnostic; not a new preregistration",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()},
        "bootstrap": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "inputs": {name: {"path": str(path.relative_to(REPO)), "sha256": v1.sha256_file(path)} for name, path in sources.items()},
        "expected_seed_rule": "Average successful saved outcomes within qid before resampling qids; descriptive method rows preserve v1 available-seed coverage.",
        "paired_complete_case_rule": config["paired_seed_rule"],
        "excess_did_estimand": "mean(method-random)_high - mean(method-random)_low; FC cancels algebraically",
        "score_definitions": {"co_check": "existing label == (bool(judge) and contains_gold is not False)", "judge_only": "existing judge"},
        "anchors_excluded": "FC/capability/M3 have separately recorded judge-only evidence and are not treated as co-check anchors.",
        "deduplication": dedup, "coverage": coverage, "historical_errors": historical_errors,
        "scores": scores, "validation": validation,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    (OUT / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    (OUT / "RESULTS.md").write_text(report(output))
    print(report(output), flush=True)


if __name__ == "__main__":
    main()
