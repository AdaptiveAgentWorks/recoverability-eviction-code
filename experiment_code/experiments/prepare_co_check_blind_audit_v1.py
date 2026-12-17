"""Prepare the frozen, reference-based co-check blind audit without API calls.

The official get_anscheck_prompt and historical _norm/gold_terms functions are
extracted with AST only. Never import wp_common or either historical QA runner:
their module-level initialization can create clients or execute model calls.
Saved hyp[:200] values of length 200 have unknown completeness and are excluded
from sampling. This builder never assigns new semantic correctness labels.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
TEST_SCRIPT = SCRIPT.with_name("test_prepare_co_check_blind_audit_v1.py")
QA = REPO / "results/full_500/qa_rows/qa_predictions.jsonl"
DATA = REPO / "data/longmemeval_s_cleaned.json"
META = REPO / "results/high_low_split/final/clean25_operand6_merged/question_frequency_table.csv"
MAIN_RUNNER = REPO / "results/full_500/scripts/qa_rows.py"
SUMMARY_RUNNER = REPO / "results/full_500/scripts/qa_ss.py"
COMMON = REPO / "experiments/wp_common.py"
OFFICIAL = REPO / "experiments/run_full_context_minimax.py"
CONTRACT = REPO / "paper_a/CO_CHECK_BLIND_AUDIT_CONTRACT_V1_2026-09-08.md"
OUT = REPO / "results/co_check_blind_audit_v1/prepared"
TAG = "WP-co-check-blind-v1-20260908"
MODES = {"safe_first", "random", "freq", "bm25"}
BUDGETS = (0.75, 0.5)
GROUPS = ("low", "mixed", "high")
STRATA = ("D", "P", "N")
CYCLES = {"D": 4, "P": 2, "N": 2}
PACKET_FIELDS = {"audit_id", "question", "reference", "hypothesis", "official_prompt"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def row_key(row: dict) -> dict:
    return {"question_id": row["question_id"], "mode": row["mode"],
            "budget": float(row["budget"]), "seed": int(row["seed"])}


def source_record(row: dict, line_number: int, raw_line: bytes | None = None) -> dict:
    canonical = canonical_json(row)
    return {"row": row, "source_line_number": line_number,
            "source_row_sha256": digest(canonical.encode() if raw_line is None else raw_line.rstrip(b"\r\n")),
            "canonical_row_sha256": digest(canonical)}


def deduplicate_records(records: list[dict]) -> tuple[list[dict], dict]:
    first, duplicate_report = {}, []
    for record in records:
        row = record["row"]
        key = canonical_json(row_key(row))
        if key not in first:
            first[key] = record
            continue
        earlier = first[key]
        changed = sorted(k for k in set(row) | set(earlier["row"]) if row.get(k) != earlier["row"].get(k))
        if set(changed) - {"hyp"}:
            raise ValueError(f"Duplicate score/coverage conflict at {key}: {changed}")
        duplicate_report.append({"row_key": row_key(row), "changed_fields": changed,
                                 "first_line_number": earlier["source_line_number"],
                                 "duplicate_line_number": record["source_line_number"],
                                 "first_row_sha256": earlier["source_row_sha256"],
                                 "duplicate_row_sha256": record["source_row_sha256"],
                                 "first_hypothesis": earlier["row"]["hyp"],
                                 "duplicate_hypothesis": row["hyp"]})
    return list(first.values()), {"rule": "keep-first by qid/mode/budget/seed; all non-hyp fields must agree",
                                  "n_raw_rows": len(records), "n_unique_rows": len(first),
                                  "n_duplicate_rows": len(duplicate_report), "duplicates": duplicate_report}


def extract_functions(path: Path, names: tuple[str, ...], namespace: dict) -> dict:
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f"Missing pure function definition in {path}")
    if any(node.decorator_list for node in nodes):
        raise ValueError("Unexpected decorated legacy function")
    isolated = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    env = {"re": re, "JudgeError": ValueError, **namespace}
    exec(compile(isolated, str(path), "exec"), env)
    return {name: env[name] for name in names}


def legacy_functions() -> dict:
    main = extract_functions(MAIN_RUNNER, ("_norm", "gold_terms"), {})
    summary = extract_functions(SUMMARY_RUNNER, ("_norm", "gold_terms"), {})
    actual = extract_functions(COMMON, ("get_anscheck_prompt",), {})
    official = extract_functions(OFFICIAL, ("get_anscheck_prompt",), {})
    # Confirm the historical saving operation itself, without running its module.
    for path in (MAIN_RUNNER, SUMMARY_RUNNER):
        tree = ast.parse(path.read_text())
        slices = [node for node in ast.walk(tree) if isinstance(node, ast.Subscript)
                  and isinstance(node.value, ast.Name) and node.value.id == "hyp"
                  and isinstance(node.slice, ast.Slice) and node.slice.lower is None
                  and isinstance(node.slice.upper, ast.Constant) and node.slice.upper.value == 200
                  and node.slice.step is None]
        if len(slices) != 1:
            raise ValueError(f"Historical hyp[:200] saving contract drift: {path}")
    return {"norm": main["_norm"], "gold_terms": main["gold_terms"],
            "summary_norm": summary["_norm"], "summary_gold_terms": summary["gold_terms"],
            "prompt": actual["get_anscheck_prompt"], "official_prompt": official["get_anscheck_prompt"]}


def hypothesis_availability(hyp: str) -> str:
    if not isinstance(hyp, str):
        raise ValueError("Saved hypothesis is not a string")
    if len(hyp) > 200:
        raise ValueError("Saved hypothesis exceeds the historical hyp[:200] boundary")
    return "lt200" if len(hyp) < 200 else "eq200_unknown_completeness"


def stratum(row: dict) -> str:
    j, c = row["judge"], row["contains_gold"]
    if j is True and c is False:
        return "D"
    if j is True and c is True:
        return "P"
    if j is False and c is False:
        return "N"
    return "other"


def validate_saved_measurements(row: dict, meta: dict, functions: dict) -> dict:
    if type(row.get("judge")) is not bool or type(row.get("label")) is not bool:
        raise ValueError("Saved judge/label is not Boolean")
    if "contains_gold" not in row or (row["contains_gold"] is not None and type(row["contains_gold"]) is not bool):
        raise ValueError("Saved containment field is missing or invalid")
    if row["label"] != (row["judge"] and row["contains_gold"] is not False):
        raise ValueError(f"Saved score contract mismatch: {row_key(row)}")
    if row["question_id"] != meta["question_id"] or row["question_type"] != meta["question_type"]:
        raise ValueError(f"Question metadata mismatch: {row_key(row)}")
    availability = hypothesis_availability(row["hyp"])
    terms = functions["gold_terms"]({"answer": meta["answer"]})
    summary_terms = functions["summary_gold_terms"]({"answer": meta["answer"]})
    if terms != summary_terms or functions["norm"](row["hyp"]) != functions["summary_norm"](row["hyp"]):
        raise ValueError("Main/summary containment definitions disagree")
    applicable = bool(terms)
    if (row["contains_gold"] is not None) != applicable:
        raise ValueError(f"Short-reference applicability mismatch: {row_key(row)}")
    replayed = availability == "lt200" and applicable
    if replayed:
        contains = any(term in functions["norm"](row["hyp"]) for term in terms)
        if contains != row["contains_gold"]:
            raise ValueError(f"Complete saved hypothesis containment mismatch: {row_key(row)}")
    return {"length_class": availability, "short_reference_applicable": applicable,
            "hypothesis_nonempty": bool(row["hyp"].strip()), "containment_replayed": replayed}


def counts(rows: list[dict]) -> dict:
    return {"n_rows": len(rows), "n_unique_qids": len({row["question_id"] for row in rows})}


def scope_inventory(rows: list[dict]) -> dict:
    result = {"total": counts(rows), "strata": {}}
    for s in (*STRATA, "other"):
        all_rows = [row for row in rows if stratum(row) == s]
        short = [row for row in all_rows if hypothesis_availability(row["hyp"]) == "lt200"]
        possible = [row for row in all_rows if hypothesis_availability(row["hyp"]) == "eq200_unknown_completeness"]
        result["strata"][s] = {
            "all_lengths": counts(all_rows), "lt200": counts(short),
            "eq200_unknown_completeness": counts(possible),
            "n_qids_in_both_length_groups": len({r["question_id"] for r in short} & {r["question_id"] for r in possible}),
            "n_empty_hypotheses": sum(not row["hyp"].strip() for row in all_rows),
            "n_not_short_reference_applicable": sum(row["contains_gold"] is None for row in all_rows),
        }
    result["unique_qid_caution"] = "Qids can occur in multiple decision/length cells. Union counts are computed from sets, never sums of cell counts."
    return result


def select_sample(candidates: list[dict]) -> tuple[list[dict], dict]:
    selected, slots, used = [], [], set()
    for s in STRATA:
        for cycle in range(CYCLES[s]):
            for budget in BUDGETS:
                for group in GROUPS:
                    eligible = [c for c in candidates if c["stratum"] == s and c["budget"] == budget and c["group"] == group
                                and c["record"]["row"]["question_id"] not in used]
                    qids = {c["record"]["row"]["question_id"] for c in eligible}
                    slot = {"slot_index": len(slots), "stratum": s, "cycle": cycle,
                            "budget": budget, "group": group, "n_unused_eligible_qids": len(qids)}
                    if not qids:
                        slots.append({**slot, "status": "SHORTFALL_NO_UNUSED_QID"})
                        continue
                    qhash = lambda q: digest(f"{TAG}|qid|{s}|{budget}|{group}|{q}")
                    qid = min(qids, key=lambda q: (qhash(q), q))
                    row_candidates = [c for c in eligible if c["record"]["row"]["question_id"] == qid]
                    rjson = lambda c: canonical_json(row_key(c["record"]["row"]))
                    rhash = lambda c: digest(TAG + "|" + rjson(c))
                    chosen = min(row_candidates, key=lambda c: (rhash(c), rjson(c)))
                    audit_id = "a_" + digest(TAG + "|audit_id|" + rjson(chosen))[:24]
                    selected.append({**chosen, "audit_id": audit_id, "slot": slot,
                                     "qid_selection_sha256": qhash(qid), "row_selection_sha256": rhash(chosen)})
                    used.add(qid)
                    slots.append({**slot, "status": "SELECTED", "audit_id": audit_id})
    if len(used) != len(selected) or len({x["audit_id"] for x in selected}) != len(selected):
        raise ValueError("Global qid or opaque audit ID uniqueness failure")
    return selected, {"n_slots": len(slots), "n_selected": len(selected),
                      "n_shortfalls": sum(x["status"] != "SELECTED" for x in slots),
                      "selected_by_stratum": {s: sum(x["stratum"] == s for x in selected) for s in STRATA},
                      "slots": slots, "shortfall_rule": "Never refill from a different cell, reorder strata, or reuse a qid"}


def validate_packet_fields(packet: dict) -> None:
    if set(packet) != PACKET_FIELDS or any(not isinstance(v, str) for v in packet.values()):
        raise ValueError("Blind packet keys must be exactly audit_id/question/reference/hypothesis/official_prompt strings")


def source_paths() -> list[Path]:
    return [QA, DATA, META, MAIN_RUNNER, SUMMARY_RUNNER, COMMON, OFFICIAL, CONTRACT, SCRIPT, TEST_SCRIPT]


def build() -> tuple[dict[str, Any], dict]:
    sources = source_paths()
    before = {str(path.relative_to(REPO)): file_digest(path) for path in sources}
    functions = legacy_functions()
    # The source JSON is loaded locally, immediately projected to these four
    # evaluation fields. No sessions, answer_session_ids, or history are used.
    dataset = json.loads(DATA.read_text())
    fields = ("question_id", "question", "answer", "question_type")
    evaluation = {str(row["question_id"]): {field: row[field] for field in fields} for row in dataset}
    if len(evaluation) != len(dataset):
        raise ValueError("Duplicate dataset qids")
    del dataset
    with META.open() as f:
        meta_rows = list(csv.DictReader(f))
    groups = {row["question_id"]: row["split_label"] for row in meta_rows}
    if len(groups) != len(meta_rows) or set(groups) != set(evaluation):
        raise ValueError("Frequency metadata/data qid coverage mismatch")
    records = []
    with QA.open("rb") as f:
        for number, raw_line in enumerate(f, 1):
            if raw_line.strip():
                records.append(source_record(json.loads(raw_line), number, raw_line))
    # Validate raw rows, including duplicates, before keeping the first record.
    validation_by_line = {}
    for record in records:
        row = record["row"]
        qid = row["question_id"]
        if qid not in evaluation:
            raise ValueError(f"QA qid absent from dataset: {qid}")
        if row["split"] != groups[qid] or row["is_abstention"] != (groups[qid] == "abstention"):
            raise ValueError(f"Saved split/answerability mismatch: {qid}")
        validation_by_line[record["source_line_number"]] = validate_saved_measurements(row, evaluation[qid], functions)
    unique, dedup = deduplicate_records(records)
    answerable = [record["row"] for record in unique if not record["row"]["is_abstention"]]
    fixed = [row for row in answerable if row["mode"] in MODES and float(row["budget"]) in BUDGETS]
    candidates, excluded = [], defaultdict(list)
    for record in unique:
        row = record["row"]
        check = validation_by_line[record["source_line_number"]]
        reasons = []
        if row["is_abstention"]:
            reasons.append("abstention")
        if row["mode"] not in MODES or float(row["budget"]) not in BUDGETS:
            reasons.append("outside_fixed_budget_modes")
        if check["length_class"] != "lt200":
            reasons.append("length_200_unknown_completeness")
        if not check["hypothesis_nonempty"]:
            reasons.append("empty_hypothesis")
        if not check["short_reference_applicable"]:
            reasons.append("short_reference_not_applicable")
        if groups[row["question_id"]] not in GROUPS:
            reasons.append("outside_low_mixed_high")
        s = stratum(row)
        if s not in STRATA:
            reasons.append("other_decision_pattern")
        for reason in reasons:
            excluded[reason].append(row)
        if not reasons:
            candidates.append({"record": record, "stratum": s, "group": groups[row["question_id"]], "budget": float(row["budget"])})
    selected, selection = select_sample(candidates)
    packets, sealed = [], []
    for chosen in selected:
        record, row = chosen["record"], chosen["record"]["row"]
        rec = evaluation[row["question_id"]]
        question, reference, hypothesis = str(rec["question"]), str(rec["answer"]), row["hyp"]
        prompt = functions["prompt"](rec["question_type"], question, reference, hypothesis, False)
        canonical_prompt = functions["official_prompt"](rec["question_type"], question, reference, hypothesis, False)
        if prompt != canonical_prompt:
            raise ValueError(f"Historical/official prompt mismatch: {chosen['audit_id']}")
        packet = {"audit_id": chosen["audit_id"], "question": question, "reference": reference,
                  "hypothesis": hypothesis, "official_prompt": prompt}
        validate_packet_fields(packet)
        packets.append(packet)
        sealed.append({"audit_id": chosen["audit_id"], "row_key": row_key(row), "stratum": chosen["stratum"],
                       "group": chosen["group"], "judge": row["judge"], "contains_gold": row["contains_gold"],
                       "label": row["label"], "source_line_number": record["source_line_number"],
                       "source_row_sha256": record["source_row_sha256"], "canonical_row_sha256": record["canonical_row_sha256"],
                       "question_type": rec["question_type"], "saved_hypothesis_length": len(hypothesis),
                       "official_prompt_sha256": digest(prompt), "slot": chosen["slot"],
                       "qid_selection_sha256": chosen["qid_selection_sha256"], "row_selection_sha256": chosen["row_selection_sha256"]})
    order = sorted([p["audit_id"] for p in packets], key=lambda a: (digest(TAG + "|presentation|" + a), a))
    rank = {audit_id: i for i, audit_id in enumerate(order)}
    packets.sort(key=lambda p: rank[p["audit_id"]])
    sealed.sort(key=lambda p: rank[p["audit_id"]])
    eligible_rows = [c["record"]["row"] for c in candidates]
    cells = {}
    for s in STRATA:
        for budget in BUDGETS:
            for group in GROUPS:
                cells[f"{s}|{budget}|{group}"] = counts([c["record"]["row"] for c in candidates if c["stratum"] == s and c["budget"] == budget and c["group"] == group])
    availability = {
        "analysis_id": "co-check-blind-availability-v1", "n_raw_rows": len(records), "n_unique_rows": len(unique),
        "answerable_all_methods": scope_inventory(answerable), "answerable_fixed_budget_modes": scope_inventory(fixed),
        "sample_eligible_complete_short_reference": scope_inventory(eligible_rows), "eligible_cells": cells,
        "excluded_reasons_nonexclusive": {reason: counts(rows) for reason, rows in sorted(excluded.items())},
        "n_raw_complete_hyp_containment_replays": sum(v["containment_replayed"] for v in validation_by_line.values()),
        "n_raw_unknown_completeness": sum(v["length_class"] != "lt200" for v in validation_by_line.values()),
        "n_score_or_containment_mismatches": 0, "new_semantic_labels": 0,
        "scope_warning": "Enriched diagnostic conditional on preserved short answers; no population error-rate or corrected matrix accuracy estimate. Qids overlap across inventory cells.",
    }
    after = {str(path.relative_to(REPO)): file_digest(path) for path in sources}
    if before != after:
        raise ValueError("Input/code/contract changed during preparation")
    payloads = {"blind_packets.jsonl": packets, "sealed_mapping.jsonl": sealed,
                "presentation_order.json": {"audit_ids": order}, "availability.json": availability,
                "selection_report.json": selection, "deduplication.json": dedup}
    manifest = {
        "protocol": "co-check-blind-audit-v1", "protocol_sha256": before[str(CONTRACT.relative_to(REPO))],
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "n_selected": len(selected),
        "n_selected_by_stratum": selection["selected_by_stratum"], "n_selection_shortfalls": selection["n_shortfalls"],
        "n_model_calls": 0, "n_error": 0, "new_semantic_labels": 0,
        "inputs": [{"path": name, "sha256": value} for name, value in sorted(before.items())], "artifacts": [],
        "sampling": {"public_tag": TAG, "strata_order": list(STRATA), "budgets_order": list(BUDGETS),
                     "groups_order": list(GROUPS), "cycles": CYCLES, "global_unique_qid": True,
                     "row_key_fields": ["question_id", "mode", "budget", "seed"],
                     "canonical_json": "UTF-8, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False",
                     "qid_hash": "SHA256(TAG+'|qid|'+stratum+'|'+str(budget)+'|'+group+'|'+qid)",
                     "row_hash": "SHA256(TAG+'|'+canonical_json(row_key_object))",
                     "audit_id": "'a_'+SHA256(TAG+'|audit_id|'+canonical_json(row_key_object))[:24]",
                     "presentation_hash": "SHA256(TAG+'|presentation|'+audit_id); tie break audit_id",
                     "hash_tie_breaks": "qid lexicographic, then canonical row-key JSON lexicographic"},
        "blind_packet_fields": sorted(PACKET_FIELDS),
        "source_row_sha256_definition": "SHA256 of original UTF-8 JSONL line bytes excluding CR/LF line terminator",
        "dataset_projection": list(fields),
        "interpretation": availability["scope_warning"],
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()},
        "validation": {"all_source_hashes_unchanged": True, "legacy_functions_ast_only": True,
                       "official_prompts_exact": True, "all_raw_saved_measurements_checked": True,
                       "blind_schema_exact": True, "global_qid_unique": True, "no_truncated_sample_hypotheses": True},
    }
    return payloads, manifest


def bytes_for(name: str, data: Any) -> bytes:
    if name.endswith(".jsonl"):
        return ("".join(canonical_json(row) + "\n" for row in data)).encode()
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def verify_frozen() -> dict:
    path = OUT / "manifest.json"
    if not path.is_file():
        raise ValueError("Cannot resume: immutable preparation has no completed manifest")
    manifest = json.loads(path.read_text())
    if manifest["protocol_sha256"] != file_digest(CONTRACT):
        raise ValueError("Frozen protocol drift")
    for item in manifest["inputs"] + manifest["artifacts"]:
        target = (REPO / item["path"]).resolve()
        if not target.is_relative_to(REPO) or file_digest(target) != item["sha256"]:
            raise ValueError(f"Frozen artifact/input fingerprint mismatch: {item['path']}")
    rebuilt, current = build()
    old_artifacts = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    for name, data in rebuilt.items():
        rel = str((OUT / name).relative_to(REPO))
        if digest(bytes_for(name, data)) != old_artifacts.get(rel):
            raise ValueError(f"Deterministic preparation replay mismatch: {name}")
    if current["n_selected"] != manifest["n_selected"] or current["sampling"] != manifest["sampling"]:
        raise ValueError("Frozen selection/config drift")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Validate and select locally without writing output")
    group.add_argument("--resume", action="store_true", help="Verify every frozen hash and exact deterministic selection; never overwrite")
    args = parser.parse_args()
    if args.resume:
        manifest = verify_frozen()
        print(canonical_json({"status": "FROZEN_RESUME_VERIFIED", "n_selected": manifest["n_selected"], "model_calls": 0}))
        return
    payloads, manifest = build()
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN_PASS", "n_selected": manifest["n_selected"],
                          "selected_by_stratum": manifest["n_selected_by_stratum"],
                          "shortfalls": manifest["n_selection_shortfalls"],
                          "availability": payloads["availability.json"], "model_calls": 0}, ensure_ascii=False, indent=2))
        return
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError("Preparation output already exists; use --resume to verify, never overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        path = OUT / name
        content = bytes_for(name, data)
        with path.open("xb") as f:
            f.write(content)
        manifest["artifacts"].append({"path": str(path.relative_to(REPO)), "sha256": digest(content), "size_bytes": len(content)})
    with (OUT / "manifest.json").open("x") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    verify_frozen()
    print(canonical_json({"status": "PREPARED_AND_FROZEN", "n_selected": manifest["n_selected"],
                          "selected_by_stratum": manifest["n_selected_by_stratum"],
                          "shortfalls": manifest["n_selection_shortfalls"], "model_calls": 0,
                          "manifest": str((OUT / "manifest.json").relative_to(REPO))}))


if __name__ == "__main__":
    main()
