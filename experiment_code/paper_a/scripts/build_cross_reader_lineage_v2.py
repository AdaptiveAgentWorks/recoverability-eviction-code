#!/usr/bin/env python3
"""Bind frozen M3 cross-reader rows, attempts and source files; strictly offline."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import statistics
from typing import Any

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "results/paper_a_cross_reader_v1_full"
OUT = RUN / "lineage_v2"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def config_key(config: dict) -> str:
    return f"{config['question_id']}__{config['mode']}__{config['budget']:.2f}__{config['seed']}"


def summarize(rows: list[dict], seeds: set[int]) -> dict:
    by_qid = defaultdict(dict)
    for row in rows:
        qid, seed = row["config"]["question_id"], row["config"]["seed"]
        assert seed not in by_qid[qid], "Duplicate qid/seed in metric"
        assert isinstance(row["judge"], bool)
        by_qid[qid][seed] = row["judge"]
    assert by_qid
    assert all(set(values) == seeds for values in by_qid.values()), "Incomplete seed coverage"
    return {"n_questions": len(by_qid), "n_rows": len(rows), "seeds": sorted(seeds),
            "mean": statistics.mean(statistics.mean(values.values()) for values in by_qid.values()),
            "successes": sum(row["judge"] for row in rows),
            "aggregation": "judge-only, seeds averaged within question, then question mean"}


def self_test() -> dict:
    rows = [{"config": {"question_id": q, "seed": s}, "judge": v}
            for q, vals in (("a", [True, False, False]), ("b", [True, True, False]))
            for s, v in enumerate(vals)]
    assert summarize(rows, {0, 1, 2})["mean"] == 0.5
    for bad in (rows[:-1], rows + rows[:1]):
        try:
            summarize(bad, {0, 1, 2})
        except AssertionError:
            pass
        else:
            raise AssertionError("Coverage/duplicate fixture was not rejected")
    return {"known_mean": "pass", "missing_seed_rejected": "pass", "duplicate_rejected": "pass"}


def main() -> None:
    checks = self_test()
    ledger = {}
    cache = {}

    def read(path: Path) -> bytes:
        path = path.resolve()
        assert path.is_relative_to(REPO)
        if path not in cache:
            data = path.read_bytes()
            key = str(path.relative_to(REPO))
            ledger[key] = {"path": key, "size_bytes": len(data), "sha256": sha(data)}
            cache[path] = data
        return cache[path]

    def load(path: Path):
        return json.loads(read(path))

    manifest = load(RUN / "manifest.json")
    frozen = manifest["frozen"]
    fingerprint = sha(json.dumps(frozen, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
    assert fingerprint == manifest["fingerprint"]
    assert len(frozen["source_hashes"]) == 7
    sources = {}
    for rel, expected in sorted(frozen["source_hashes"].items()):
        actual = sha(read(REPO / rel))
        assert actual == expected, f"Frozen source hash mismatch: {rel}"
        sources[rel] = {"frozen_sha256": expected, "current_sha256": actual, "verified": True}
    sample = load(REPO / "paper_a/cross_reader_sample_v1.json")
    qids = sample["question_ids"]
    assert len(qids) == len(set(qids)) == sample["sample_size"] == 100
    assert sample["outcome_fields_read"] == []
    qid_hash = sha(json.dumps(qids, separators=(",", ":")).encode())
    assert qid_hash == frozen["sample_qids_sha256"] == sample["question_ids_sha256"]
    expected_configs = []
    for qid in qids:
        for mode in ("safe_first", "random"):
            for budget in (0.75, 0.5):
                for seed in (0, 1, 2):
                    expected_configs.append({"question_id": qid, "mode": mode, "budget": budget, "seed": seed})
        expected_configs += [{"question_id": qid, "mode": "allstore", "budget": 1.0, "seed": 0},
                             {"question_id": qid, "mode": "none", "budget": 0.0, "seed": 0}]
    assert [config_key(c) for c in expected_configs] == frozen["config_keys"]
    expected = {sha(config_key(c).encode())[:24]: c for c in expected_configs}
    assert len(expected) == manifest["planned_new_rows"] == 1400
    row_paths = sorted((RUN / "rows").glob("*.json"))
    attempt_paths = sorted((RUN / "attempts").glob("*.json"))
    error_paths = sorted((RUN / "errors").glob("*.json"))
    assert len(row_paths) == 1400 and len(attempt_paths) == 2812 and not error_paths
    assert {p.stem for p in row_paths} == set(expected)
    rows = {}
    for path in row_paths:
        row = load(path)
        cid = path.stem
        assert row["config_id"] == cid and row["config"] == expected[cid]
        assert row["fingerprint"] == fingerprint and row["is_abstention"] is False
        assert row["row_version"] == frozen["protocol"]
        assert isinstance(row["judge"], bool)
        rows[cid] = row
    attempts = defaultdict(list)
    attempt_states = Counter()
    failed_attempts = []
    for path in attempt_paths:
        attempt = load(path)
        cid, stage, num = attempt["config_id"], attempt["stage"], attempt["attempt"]
        assert path.name == f"{cid}__{stage}__{num}.json"
        assert cid in expected and stage in ("qa", "judge") and num in (1, 2)
        assert attempt["config"] == expected[cid] and attempt["fingerprint"] == fingerprint
        assert attempt["model"] == frozen[f"{stage}_model"]
        assert attempt["status"] in ("SUCCESS", "ERROR")
        if attempt["status"] == "SUCCESS":
            assert attempt["content"] and attempt["content_sha256"] == sha(attempt["content"].encode())
        else:
            failed_attempts.append({"path": str(path.relative_to(REPO)), "config_id": cid, "stage": stage,
                                    "attempt": num, "error_type": attempt["error_type"], "error": attempt["error"]})
        attempts[(cid, stage)].append(attempt)
        attempt_states[(stage, attempt["status"], num)] += 1
    assert len(attempts) == 2800 and len(failed_attempts) == 12
    for (cid, stage), records in attempts.items():
        records.sort(key=lambda a: a["attempt"])
        assert [a["attempt"] for a in records] == list(range(1, len(records) + 1))
        assert len({a["prompt_sha256"] for a in records}) == 1
        assert records[-1]["status"] == "SUCCESS"
        assert all(a["status"] == "ERROR" for a in records[:-1])
        success = records[-1]
        if stage == "qa":
            assert success["content"] == rows[cid]["hypothesis"]
            assert success["prompt_sha256"] == rows[cid]["qa_prompt_sha256"]
            assert "<think>" not in success["content"].lower()
        else:
            assert success["content"] == rows[cid]["judge_raw"]
            assert success["content"].strip().lower() in ("yes", "no")
            assert rows[cid]["judge"] == (success["content"].strip().lower() == "yes")
        assert success.get("usage") == rows[cid][f"{stage}_usage"]
    # Bind the actual sampled stores, then replay only pure AST methods. No runner imports.
    stores = {qid: load(REPO / f"results/full_500/stores/{qid}.json") for qid in qids}
    scores = load(REPO / "results/full_500/probe_b2/scores_b2.json")
    for qid, store in stores.items():
        assert store["n_canonical"] == len(store["canonical"])
        assert set(scores[qid]) == {c["memory_fact_id"] for c in store["canonical"]}
    runner = read(REPO / "paper_a/scripts/run_cross_reader_robustness_v1.py").decode()
    names = {"irr_map", "keep_set", "render_store", "context_for"}
    functions = [n for n in ast.parse(runner).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {f.name for f in functions} == names
    env = {"Any": Any, "random": random}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "pure_cross_reader_functions", "exec"), env)
    for cid, row in rows.items():
        context, n_keep, n_canonical = env["context_for"](row["config"], stores, scores)
        assert sha(context.encode()) == row["context_sha256"]
        assert (n_keep, n_canonical) == (row["n_keep"], row["n_canonical"])
    reused = load(RUN / "full_context_reused.json")
    assert reused["source_path"] == "results/full_context_minimax/predictions.jsonl"
    assert reused["source_sha256"] == frozen["source_hashes"][reused["source_path"]]
    fc_source = [json.loads(l) for l in read(REPO / reused["source_path"]).decode().splitlines() if l.strip()]
    selected_fc = [row for row in fc_source if row["question_id"] in set(qids)]
    assert len(selected_fc) == 100 and {r["question_id"] for r in selected_fc} == set(qids)
    assert selected_fc == reused["rows"]
    assert all(isinstance(r["label"], bool) and r["is_abstention"] is False for r in selected_fc)
    fc_summary = load(REPO / "results/full_context_minimax/summary.json")
    assert fc_summary["model_qa"] == frozen["qa_model"] and fc_summary["model_judge"] == frozen["judge_model"]
    for key, value in {"temperature": 0.0, "history_format": "nl", "useronly": False, "cot": False,
                       "qa_max_completion_tokens": 500, "judge_max_completion_tokens": 2048}.items():
        assert fc_summary["config"][key] == value
    status = load(RUN / "status.json")
    assert status["status"] == "RUN_COMPLETE" and status["fingerprint"] == fingerprint
    assert status["planned_new_rows"] == status["completed_new_rows"] == 1400
    assert status["unresolved_errors"] == 0 and status["reused_full_context_rows"] == 100
    analysis = load(RUN / "analysis.json")
    assert analysis["input_fingerprint"] == fingerprint
    assert analysis["input_status_sha256"] == sha(read(RUN / "status.json"))
    metrics = {"full_context": {"n_questions": 100, "n_rows": 100,
                               "mean": statistics.mean(r["label"] for r in selected_fc),
                               "successes": sum(r["label"] for r in selected_fc),
                               "aggregation": "judge-only label from exact reused M3 full-context source"}}
    for mode, budget in (("none", 0.0), ("allstore", 1.0), ("safe_first", 0.75), ("safe_first", 0.5),
                         ("random", 0.75), ("random", 0.5)):
        group = [r for r in rows.values() if r["config"]["mode"] == mode and r["config"]["budget"] == budget]
        metrics[f"{mode}@{budget}"] = summarize(group, {0, 1, 2} if mode in ("safe_first", "random") else {0})
        assert metrics[f"{mode}@{budget}"]["n_questions"] == 100
    for mode, label in (("full_context", "full_context_accuracy"), ("none@0.0", "no_memory_accuracy"),
                        ("allstore@1.0", "allstore_accuracy")):
        assert abs(metrics[mode]["mean"] - analysis["capability_gate"][label]) < 1e-12
    for budget in (0.75, 0.5):
        for mode in ("safe_first", "random"):
            assert abs(metrics[f"{mode}@{budget}"]["mean"] - analysis["policy"][str(budget)][f"{mode}_accuracy"]) < 1e-12
        assert abs(metrics[f"safe_first@{budget}"]["mean"] - metrics[f"random@{budget}"]["mean"]
                   - analysis["policy"][str(budget)]["paired_difference"]) < 1e-12
    read(Path(__file__))
    # Explicit original paths only: never recurse over RUN or include lineage_v2 outputs in itself.
    assert not any((REPO / p).is_relative_to(OUT) for p in ledger)
    checks.update({"seven_frozen_source_hashes": "pass", "frozen_manifest_fingerprint": "pass",
                   "all_expected_configurations": 1400, "row_attempt_identity_content_usage": 1400,
                   "successful_stage_chains": 2800, "exact_prompt_retry_chains": 12,
                   "replayed_context_hashes_and_retained_counts": 1400,
                   "full_context_reused_rows_equal_source": 100, "existing_analysis_means": "pass",
                   "original_status_errors": "pass", "no_output_self_inclusion": "pass"})
    OUT.mkdir(parents=True, exist_ok=True)
    ledger_path = OUT / "input_hashes.jsonl.gz"
    with ledger_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            for record in sorted(ledger.values(), key=lambda r: r["path"]):
                stream.write((json.dumps(record, sort_keys=True) + "\n").encode())
    result = {"version": "paper_a_cross_reader_lineage_v2", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Offline evidence binding and independent judge-only mean replay. No new API calls, no changes to v1 artifacts, no new experiment or confidence intervals.",
              "original_run_fingerprint": fingerprint, "source_hashes": sources,
              "coverage": {"sample_question_ids": 100, "configurations_per_question": 14, "new_rows": 1400,
                           "attempt_files": 2812, "reused_full_context_rows": 100, "sampled_store_files": 100,
                           "unresolved_errors": 0, "error_files": len(error_paths),
                           "errors_directory_exists": (RUN / "errors").exists()},
              "attempts": {"success": 2800, "error": 12, "recovered_retry_chains": 12,
                           "by_stage_status_attempt": [{"stage": k[0], "status": k[1], "attempt": k[2], "count": v}
                                                        for k, v in sorted(attempt_states.items())],
                           "failed_attempts": failed_attempts},
              "metrics": metrics, "validation": checks,
              "ledger": {"path": str(ledger_path.relative_to(REPO)), "sha256": sha(ledger_path.read_bytes()),
                         "n_files": len(ledger), "total_input_bytes": sum(r["size_bytes"] for r in ledger.values()),
                         "record_fields": ["path", "size_bytes", "sha256"], "gzip_mtime": 0,
                         "enumeration": "Seven frozen sources, four original root JSON artifacts, explicit rows/*.json, attempts/*.json, errors/*.json, 100 sampled stores, this offline script. No recursion into new lineage output."},
              "script_sha256": sha(read(Path(__file__)))}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"coverage": result["coverage"], "metrics": {k: v["mean"] for k, v in metrics.items()},
                      "ledger_files": len(ledger), "validation": checks}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    else:
        main()
