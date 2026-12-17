"""Post-hoc cache-lineage sensitivity; immutable v2 remains primary.

Exclusion metadata is validated before QA outcomes are loaded. Only pure
offline v1/v2 analysis modules are imported; no API runner or client is used.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
V2_SCRIPT = HERE.with_name("analyze_dual_score_v2.py")
spec = importlib.util.spec_from_file_location("paper_a_dual_score_v2", V2_SCRIPT)
assert spec is not None and spec.loader is not None
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
OUT = REPO / "results/full_500/cache_sensitivity_v1"
EXCLUSIONS = REPO / "results/full_500/backing_survival_v1/cache_lineage_exclusions.json"
EXCLUSIONS_SHA256 = "9522a5cc25730e3508c7c62f8bc323e0d4c363bf9f3f3b1cadc24f19a63f061f"
CONTRACT = REPO / "paper_a/CACHE_SENSITIVITY_CONTRACT_2026-09-08.md"
FULL = REPO / "results/full_500/stats_dual_score_v2/analysis.json"


def sha(path: Path) -> str:
    return v2.v1.sha256_file(path)


def remove_qids(rows: list[dict], excluded: set[str]) -> list[dict]:
    return [row for row in rows if row["question_id"] not in excluded]


def validate_exclusions() -> tuple[dict, set[str]]:
    if not EXCLUSIONS.is_file():
        raise FileNotFoundError("Frozen exclusion manifest is required before QA access")
    assert sha(EXCLUSIONS) == EXCLUSIONS_SHA256, "Frozen exclusion manifest changed"
    manifest = json.loads(EXCLUSIONS.read_text())
    assert manifest["selection_reads_qa_outcomes"] is False
    assert manifest["n_sidecars"] == len(manifest["sources"]) == 18
    assert manifest["n_items"] == len(manifest["items"]) == 18
    excluded = set(manifest["question_ids"])
    assert manifest["question_ids"] == sorted(excluded)
    assert len(excluded) == manifest["n_question_ids"] == 17
    assert excluded == {item["question_id"] for item in manifest["items"]}
    cache_root = REPO / "results/full_500/probe_b2/llm_cache"
    current = {str(p.relative_to(REPO)) for p in cache_root.glob("*.invalid*.json")}
    assert current == {item["path"] for item in manifest["sources"]}, "Invalid sidecar inventory changed"
    for item in manifest["sources"]:
        path = REPO / item["path"]
        assert sha(path) == item["sha256"], item["path"]
        assert path.stat().st_size == item["size_bytes"]
    return manifest, excluded


def fixtures() -> dict:
    rows = []
    for mode in ("safe_first", "random", "freq"):
        for budget in (0.5, 0.75):
            for qid in ("retained", "excluded"):
                for seed in sorted(v2.expected_seeds(mode)):
                    rows.append({"question_id": qid, "mode": mode, "budget": budget,
                                 "seed": seed, "label": qid == "excluded", "judge": True,
                                 "contains_gold": None, "is_abstention": False})
    filtered = remove_qids(rows, {"excluded"})
    assert {row["question_id"] for row in filtered} == {"retained"}
    assert remove_qids(rows, set()) == rows
    assert remove_qids(rows, {"unknown"}) == rows
    checks = []
    for mode in ("safe_first", "random", "freq"):
        for budget in (0.5, 0.75):
            grouped = v2.grouped_rows(filtered, mode, budget)
            assert set(grouped) == {"retained"}
            assert set(grouped["retained"]) == v2.expected_seeds(mode)
            checks.append(f"{mode}@{budget}: identical retained qid and unchanged seed identities")
    return {"passed": True, "checks": checks,
            "outcome_independence": "Filter inspects question_id only; fixture removes excluded qid uniformly despite different outcomes.",
            "unknown_or_empty_exclusion_is_identity": True}


def validate_cases(scores: dict, rows: list[dict], excluded: set[str], split: dict) -> dict:
    assert not ({row["question_id"] for row in rows} & excluded)
    checks = []
    for metric, result in scores.items():
        field = v2.SCORE_FIELDS[metric]
        for mode, budget in v2.CONFIGURATIONS:
            grouped = v2.grouped_rows(rows, mode, budget)
            assert not (set(grouped) & excluded)
            assert len(grouped) == result["methods"][f"{mode}@{budget}"]["n_questions"]
            assert all(set(by_seed) <= v2.expected_seeds(mode) for by_seed in grouped.values())
        for budget in (0.75, 0.5):
            left = v2.complete_scores(rows, "safe_first", budget, field)
            right = v2.complete_scores(rows, "random", budget, field)
            common = set(left) & set(right)
            pair = result["safe_first_vs_random"][str(budget)]
            assert len(common) == pair["n_questions_complete_pair"]
            assert abs(pair["left_mean"] - np.mean([left[q] for q in sorted(common)])) < 1e-12
            assert abs(pair["right_mean"] - np.mean([right[q] for q in sorted(common)])) < 1e-12
            assert all(v["n_questions"] == len(common) for v in pair["aligned_seed_comparisons"].values())
            for mode in ("safe_first", "freq"):
                method = v2.complete_scores(rows, mode, budget, field)
                group_common = set(method) & set(right)
                key = f"{mode}@{budget}"
                for group in ("low", "high"):
                    qids = sorted(q for q in group_common if split[q] == group)
                    component = result["paired_group_changes"][key][group]
                    assert component["n_questions_complete_pair"] == len(qids)
                    assert result["excess_did"][key][f"n_{group}"] == len(qids)
                    assert abs(component["left_mean"] - np.mean([method[q] for q in qids])) < 1e-12
                    assert abs(component["right_mean"] - np.mean([right[q] for q in qids])) < 1e-12
        checks.append(f"{metric}: excluded/no-overlap, all method coverage, complete pairs and same-case group means")
    return {"passed": True, "checks": checks}


def compare(full: dict, subset: dict) -> dict:
    result = {}
    for metric in v2.SCORE_FIELDS:
        result[metric] = {}
        for section in ("methods", "safe_first_vs_random", "excess_did", "paired_group_changes", "session_summary_vs_safe_first_75"):
            result[metric][section] = {"full_frozen": full["scores"][metric][section], "excluded_qids": subset[metric][section]}
    return result


def format_estimate(item: dict, kind: str) -> str:
    if kind == "paired":
        point, ci = item["safe_first_minus_random"], item["paired_qid_bootstrap_ci95"]
    else:
        point, ci = item["excess_did"], item["stratified_qid_bootstrap_ci95"]
    return f"{point:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def report(output: dict, full: dict) -> str:
    e = output["exclusion"]
    lines = ["# Post-hoc cache-lineage sensitivity", "",
             "> 事后诊断；全量 v2 仍是冻结的主分析。本分析不修改 probe labels，不恢复质量门，不评估修正后的 policy。", "",
             f"- 在读取 sensitivity QA outcomes 前验证冻结 manifest（SHA256 `{EXCLUSIONS_SHA256}`）：全部 18 invalid sidecars 的 17 个 qids，含 {e['n_excluded_answerable']} answerable 和 {e['n_excluded_abstention']} abstention。",
             "- 统一从所有 method、budget、seed 排除这些 qids；不按效果、当前 glob 次序或 12 个可覆盖 valid cache 的旁档子集挑选。",
             "- 与 v2 相同 B=10000、原 seed=20260813、配置和 RNG 顺序；新增组内诊断 seed=20260908。所有 paired comparisons 要求双方预期 seeds 完整。",
             "- Full 与 subset 都是 observed complete-case estimates；原矩阵仍有 4 个缺失 answerable outcomes，未追加调用或填补。",
             "- 正向子集结果只说明已观测收益不完全依赖这些有 cache 异常的 stores，不解除完整协议的历史缺口。", ""]
    for metric, subset in output["scores"].items():
        original = full["scores"][metric]
        lines += [f"## {metric}", "", "| paired safe-first − random | full frozen | excluded qids | full n / subset n |",
                  "|---|---:|---:|---:|"]
        for budget, item in subset["safe_first_vs_random"].items():
            old = original["safe_first_vs_random"][budget]
            lines.append(f"| @{budget} | {format_estimate(old, 'paired')} | {format_estimate(item, 'paired')} | {old['n_questions_complete_pair']}/{item['n_questions_complete_pair']} |")
        lines += ["", "| excess-DiD | full frozen | excluded qids | subset low/high n |", "|---|---:|---:|---:|"]
        for key, item in subset["excess_did"].items():
            old = original["excess_did"][key]
            lines.append(f"| {key} | {format_estimate(old, 'did')} | {format_estimate(item, 'did')} | {item['n_low']}/{item['n_high']} |")
        lines += ["", "组内 CI 为 post-hoc unadjusted；跨 0 不是等效或无伤害。下表两方法均值在相同 complete qids 上计算。", "",
                  "| subset condition / group | method / random | delta [95% CI] | n |", "|---|---:|---:|---:|"]
        for key, groups in subset["paired_group_changes"].items():
            for group, item in groups.items():
                ci = item["paired_qid_bootstrap_ci95"]
                lines.append(f"| {key}/{group} | {item['left_mean']:.4f}/{item['right_mean']:.4f} | {item['left_minus_right']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {item['n_questions_complete_pair']} |")
        lines += ["", "全部 method accuracy、survival、seed alignment 和 summary comparison 亦保留在 analysis.json 的 scores/comparison。", ""]
    lines += ["## 覆盖与验证", "", "| subset config | any-result qids / complete qids | missing seeds |", "|---|---:|---|"]
    for key, item in output["coverage"]["method_coverage"].items():
        lines.append(f"| {key} | {item['n_questions_any_result']}/{item['n_questions_complete']} | {item['missing_seeds_by_qid']} |")
    lines += ["", "- PASS：18 个旁档、17 qids 和来源 SHA 校验先于 QA 读取；全部排除 qids 无方法结果残留。",
              "- PASS：bounded exclusion/identity/seed fixtures；两计分口径完整 seed 和 paired-group 同 qids 复核。",
              "- PASS：所有原始 inputs 与 v2 full result 在分析前后 hash 不变；未调用 v2 full replay（子集不应等于全量）。",
              "- `analysis.json` 绑定合同、排除名单、原分析及代码、输入、配置与环境；原 error counts 单独保存在 full_matrix_historical_errors。"]
    return "\n".join(lines) + "\n"


def main() -> None:
    # Deliberate ordering: freeze/cache-only validation before reading QA outcomes.
    manifest, excluded = validate_exclusions()
    validation = {"bounded_fixtures": fixtures(), "exclusion_manifest_validated_before_qa_read": True}
    print("PASS: frozen cache-only exclusions and bounded fixtures", flush=True)
    full = json.loads(FULL.read_text())
    assert full["primary_metric"] == "co_check"
    assert full["bootstrap"]["replicates"] == v2.v1.B == 10000
    assert full["bootstrap"]["seed"] == v2.v1.BOOTSTRAP_SEED == 20260813
    source_paths = {name: REPO / item["path"] for name, item in full["inputs"].items()}
    source_paths.update({"full_v2_result": FULL, "sensitivity_analysis_code": HERE,
                         "sensitivity_contract": CONTRACT, "frozen_exclusions": EXCLUSIONS})
    source_paths.update({f"invalid_sidecar_{i:02}": REPO / item["path"] for i, item in enumerate(manifest["sources"])})
    before = {name: sha(path) for name, path in source_paths.items()}
    for name, item in full["inputs"].items():
        assert before[name] == item["sha256"], f"v2 source drift: {name}"
    with v2.v1.META_CSV.open() as f:
        meta = {r["question_id"]: r for r in csv.DictReader(f)}
    assert excluded <= set(meta), "Exclusion qids absent from frozen metadata"
    n_excluded_answerable = sum(meta[q]["split_label"] != "abstention" for q in excluded)
    assert n_excluded_answerable == 16
    filtered_meta = {q: row for q, row in meta.items() if q not in excluded}
    split = {q: row["split_label"] for q, row in filtered_meta.items()}
    raw = [json.loads(line) for line in v2.v1.PRED.read_text().splitlines() if line.strip()]
    rows, dedup = v2.v1.load_rows()
    filtered_raw, filtered_rows = remove_qids(raw, excluded), remove_qids(rows, excluded)
    validation["subset_score_consistency"] = v2.score_consistency(filtered_raw)
    coverage = v2.coverage_audit(filtered_rows, filtered_raw, filtered_meta)
    scores = {}
    for metric, field in v2.SCORE_FIELDS.items():
        print(f"Calculating {metric}: identical v2 algorithm on frozen-exclusion subset", flush=True)
        scores[metric] = v2.original_statistics(filtered_rows, split, field)
        v2.add_diagnostics(scores[metric], filtered_rows, split, field)
    validation["same_cases"] = validate_cases(scores, filtered_rows, excluded, split)
    after = {name: sha(path) for name, path in source_paths.items()}
    assert before == after, "An input changed during analysis"
    validation["all_input_hashes_unchanged"] = {"passed": True, "n_files": len(before)}
    config = {**full["bootstrap"], "excluded_question_ids": sorted(excluded),
              "exclusion_manifest_sha256": EXCLUSIONS_SHA256,
              "analysis_status": "post-hoc sensitivity; frozen full v2 remains primary"}
    output = {
        "analysis_id": "paper-a-cache-lineage-sensitivity-v1", "primary_metric": "co_check", "secondary_metric": "judge_only",
        "analysis_status": "post-hoc diagnostic sensitivity, not replacement primary or repaired policy evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()},
        "bootstrap": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "inputs": {name: {"path": str(path.relative_to(REPO)), "sha256": before[name]} for name, path in source_paths.items()},
        "exclusion": {"manifest": str(EXCLUSIONS.relative_to(REPO)), "manifest_sha256": EXCLUSIONS_SHA256,
                      "criterion": manifest["criterion"], "question_ids": sorted(excluded),
                      "question_ids_sha256": hashlib.sha256(("\n".join(sorted(excluded)) + "\n").encode()).hexdigest(),
                      "n_sidecars": 18, "n_excluded_question_ids": len(excluded), "n_excluded_answerable": n_excluded_answerable,
                      "n_excluded_abstention": len(excluded) - n_excluded_answerable,
                      "n_excluded_raw_rows": len(raw) - len(filtered_raw), "n_excluded_unique_rows": len(rows) - len(filtered_rows)},
        "full_matrix_deduplication": dedup,
        "sensitivity_n_raw_rows": len(filtered_raw), "sensitivity_n_unique_rows": len(filtered_rows),
        "full_matrix_historical_errors": full["historical_errors"],
        "full_matrix_coverage": full["coverage"], "coverage": coverage,
        "score_definitions": full["score_definitions"], "paired_complete_case_rule": full["paired_complete_case_rule"],
        "scores": scores, "comparison": compare(full, scores), "validation": validation,
        "interpretation_limit": "This sensitivity checks dependence on stores associated with all invalid sidecars. It does not repair probe labels, recover a quality gate, establish historical glob order, or evaluate a corrected policy.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    (OUT / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    (OUT / "RESULTS.md").write_text(report(output, full))
    print(report(output, full), flush=True)


if __name__ == "__main__":
    main()
