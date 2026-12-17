"""Read-only offline analysis of the bounded blinded reference audit.

Does not import the API runner, load credentials/.env, issue requests, assign
new semantic labels, or replace historical matrix labels. Official prompt code
is extracted by AST only. Complete D/P/N tables require a verified full run;
stopped/incomplete runs report calibration, coverage and technical evidence only.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/co_check_blind_audit_v1"
SCRIPT = Path(__file__).resolve()
TEST = SCRIPT.with_name("test_analyze_co_check_blind_audit_v1.py")
MODELS = ("glm-5.2", "MiniMax-M3")
EXPECTED_CONFIG = {
    "models": list(MODELS), "temperature": 0, "max_completion_tokens": 2048,
    "m3_extra_body": {"thinking": {"type": "disabled"}},
    "max_attempts_per_request": 2, "max_total_attempts": 224,
    "request_wall_seconds": 90, "run_wall_seconds": 1800,
    "parse": "standalone yes/no only", "protocol": "co_check_blind_audit_v1",
}


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def file_sha(path: Path) -> str:
    return sha(path.read_bytes())


class Evidence:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.hashes: dict[str, str] = {}

    def path(self, value: str | Path) -> Path:
        path = Path(value)
        path = (self.root / path if not path.is_absolute() else path).resolve()
        if not path.is_relative_to(self.root) or path.name in {".env", "sdk_api.md"}:
            raise ValueError("Evidence path is outside the analysis scope or names credentials")
        return path

    def read(self, value: str | Path) -> bytes:
        path = self.path(value)
        raw = path.read_bytes()
        name = str(path.relative_to(self.root))
        current = sha(raw)
        if name in self.hashes and self.hashes[name] != current:
            raise ValueError(f"Evidence changed during reading: {name}")
        self.hashes[name] = current
        return raw

    def load(self, value: str | Path) -> Any:
        return json.loads(self.read(value))

    def jsonl(self, value: str | Path) -> list[dict]:
        return [json.loads(line) for line in self.read(value).splitlines() if line.strip()]

    def check_hash(self, path: str | Path, expected: str) -> None:
        if sha(self.read(path)) != expected:
            raise ValueError(f"Frozen hash mismatch: {self.path(path).relative_to(self.root)}")

    def finish(self) -> list[dict]:
        for name, expected in self.hashes.items():
            if file_sha(self.root / name) != expected:
                raise ValueError(f"Evidence changed during analysis: {name}")
        return [{"path": name, "sha256": value} for name, value in sorted(self.hashes.items())]


def official_function(source: bytes):
    tree = ast.parse(source.decode())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_anscheck_prompt"]
    if len(nodes) != 1 or nodes[0].decorator_list:
        raise ValueError("Official prompt definition unavailable")
    env = {"JudgeError": ValueError}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "official_prompt_ast_only", "exec"), env)
    return env["get_anscheck_prompt"]


def parse_verdict(content: str) -> bool:
    if not isinstance(content, str) or content.strip().lower() not in {"yes", "no"}:
        raise ValueError("Non-standalone semantic verdict cannot count as success")
    return content.strip().lower() == "yes"


def verify_success(model: str, record: dict, raw: dict) -> None:
    requested = {"model": model, "temperature": 0, "max_completion_tokens": 2048}
    if model == "MiniMax-M3":
        requested["extra_body"] = EXPECTED_CONFIG["m3_extra_body"]
    if raw.get("status") != "RETURNED" or raw.get("requested_config") != requested:
        raise ValueError("Raw returned/config identity mismatch")
    if raw.get("raw_response", {}).get("model") != model:
        raise ValueError("Returned SDK model identity differs from the frozen requested model")
    choices = raw.get("raw_response", {}).get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected exactly one SDK completion")
    choice = choices[0]
    message = choice.get("message", {})
    content = message.get("content")
    if not isinstance(content, str) or choice.get("finish_reason") != "stop":
        raise ValueError("SDK completion is missing or incomplete")
    if message.get("refusal") or message.get("tool_calls") or message.get("function_call"):
        raise ValueError("Refusal/tool response is not a verdict")
    if content.strip() != raw.get("content") or raw.get("content") != record.get("content"):
        raise ValueError("Original SDK content, raw wrapper and successful record disagree")
    if model == "MiniMax-M3" and "<think>" in content.lower():
        raise ValueError("M3 thinking configuration failure")
    if type(record.get("verdict")) is not bool or parse_verdict(content) != record["verdict"]:
        raise ValueError("Stored Boolean verdict disagrees with original SDK content")
    if sha(record["content"]) != record.get("content_sha256"):
        raise ValueError("Successful content digest mismatch")
    if record.get("usage") != raw["raw_response"].get("usage"):
        raise ValueError("Usage evidence mismatch")


def public_error_reason(record: dict, raw: dict | None) -> str:
    """Summarize category only: never echo provider request/account identifiers."""
    evidence = str(record.get("error", "")) + " " + str((raw or {}).get("error", ""))
    if "InvalidSubscription" in evidence:
        return "provider InvalidSubscription"
    if "429" in evidence or "RateLimit" in evidence:
        return "provider rate limit"
    if "TIMEOUT" in evidence.upper() or "Timeout" in evidence:
        return "request timeout"
    if "EMPTY" in evidence.upper():
        return "empty response"
    if "UNKNOWN_PRIOR_ATTEMPT" in evidence or record.get("status") == "STARTED":
        return "unknown interrupted attempt"
    if "INVALID" in evidence.upper() or "VERDICT" in evidence.upper():
        return "invalid response or configuration"
    return "technical request failure"


def analyze_run(root: Path, run_dir: Path) -> tuple[dict, list[dict]]:
    root, run_dir = root.resolve(), run_dir.resolve()
    evidence = Evidence(root)
    run = evidence.load(run_dir / "run_manifest.json")
    status = evidence.load(run_dir / "status.json")
    frozen = run["frozen"]
    fingerprint = sha(canonical(frozen))
    if run.get("fingerprint") != fingerprint or status.get("fingerprint") != fingerprint:
        raise ValueError("Run/status frozen fingerprint mismatch")
    if frozen.get("config") != EXPECTED_CONFIG:
        raise ValueError("Frozen model/protocol configuration drift")
    if not 1 <= run["api_max_rpm"] <= 20 or not 1 <= run["api_concurrency"] <= 2:
        raise ValueError("Transport bounds exceed the frozen contract")
    for path, expected in frozen["source_hashes"].items():
        evidence.check_hash(path, expected)
    prepared_dir = run_dir / "prepared"
    prepared = evidence.load(prepared_dir / "manifest.json")
    for item in prepared["inputs"] + prepared["artifacts"]:
        evidence.check_hash(item["path"], item["sha256"])
    contract = root / "paper_a/CO_CHECK_BLIND_AUDIT_CONTRACT_V1_2026-09-08.md"
    evidence.check_hash(contract, prepared["protocol_sha256"])
    packets = evidence.jsonl(prepared_dir / "blind_packets.jsonl")
    # Sealed selection metadata is intentionally read only by this offline join.
    mapping = evidence.jsonl(prepared_dir / "sealed_mapping.jsonl")
    order = evidence.load(prepared_dir / "presentation_order.json")["audit_ids"]
    by_id = {row["audit_id"]: row for row in packets}
    sealed = {row["audit_id"]: row for row in mapping}
    n = prepared["n_selected"]
    if not 0 < n <= 48 or len(packets) != len(by_id) or len(mapping) != len(sealed):
        raise ValueError("Sample size/duplicate audit identity mismatch")
    if len(set(order)) != n or len(order) != n or set(order) != set(by_id) or set(order) != set(sealed) or frozen["audit_ids"] != order:
        raise ValueError("Packet, mapping and presentation identity mismatch")
    if len({row["row_key"]["question_id"] for row in mapping}) != n:
        raise ValueError("Selected qids are not globally unique")
    prompt_fn = official_function(evidence.read(root / "experiments/wp_common.py"))
    for audit_id, packet in by_id.items():
        if set(packet) != {"audit_id", "question", "reference", "hypothesis", "official_prompt"} or not 0 < len(packet["hypothesis"]) < 200:
            raise ValueError("Blind field or complete-hypothesis contract violation")
        meta = sealed[audit_id]
        j, c = meta["judge"], meta["contains_gold"]
        expected_stratum = "D" if j is True and c is False else "P" if j is True and c is True else "N" if j is False and c is False else "other"
        if meta["stratum"] != expected_stratum or expected_stratum == "other" or meta["label"] != (j and c is not False) or meta["group"] not in {"low", "mixed", "high"}:
            raise ValueError("Sealed stratum/score metadata contradiction")
        if "question_type" in meta and packet["official_prompt"] != prompt_fn(meta["question_type"], packet["question"], packet["reference"], packet["hypothesis"], False):
            raise ValueError("Benchmark prompt is not the unchanged official template")
    control_rows = evidence.load(run_dir / "calibration_v1.json")["fixtures"]
    controls = {}
    for row in control_rows:
        if type(row.get("expected")) is not bool:
            raise ValueError("Calibration expected value is not Boolean")
        controls[row["audit_id"]] = {**row, "official_prompt": prompt_fn(row["question_type"], row["question"], row["reference"], row["hypothesis"], False)}
    if len(controls) != len(control_rows) or len(controls) != 8 or set(controls) & set(by_id):
        raise ValueError("Calibration identity/count mismatch")
    if {audit_id: sha(row["official_prompt"]) for audit_id, row in controls.items()} != frozen["calibration_prompts"]:
        raise ValueError("Calibration prompt digest mismatch")
    cases = {("calibration", audit_id): row for audit_id, row in controls.items()}
    cases.update({("benchmark", audit_id): row for audit_id, row in by_id.items()})
    attempt_paths = sorted((run_dir / "attempts").glob("*.json"))
    raw_paths = sorted(path for path in (run_dir / "raw").glob("*") if path.is_file())
    before_inventory = [str(path.relative_to(root)) for path in attempt_paths + raw_paths]
    if len(attempt_paths) > 224:
        raise ValueError("Global attempt cap exceeded")
    grouped, raw_by_attempt, all_records = defaultdict(list), {}, []
    for path in attempt_paths:
        row = evidence.load(path)
        model, audit_id, phase = row["model"], row["audit_id"], row["phase"]
        if model not in MODELS or (phase, audit_id) not in cases:
            raise ValueError("Attempt model/audit/phase identity is unknown")
        case = cases[(phase, audit_id)]
        cid = sha(model + "|" + audit_id)[:24]
        index = row["attempt"]
        if type(index) is not int or path.name != f"{cid}__{index}.json" or not 1 <= index <= 2:
            raise ValueError("Attempt filename/index mismatch")
        if row.get("fingerprint") != fingerprint or row.get("config") != EXPECTED_CONFIG or row.get("prompt_sha256") != sha(case["official_prompt"]):
            raise ValueError("Attempt fingerprint/config/prompt drift")
        if row.get("status") not in {"STARTED", "ERROR", "SUCCESS"}:
            raise ValueError("Attempt has unsupported lifecycle status")
        started = datetime.fromisoformat(row["started_at"])
        if started < datetime.fromisoformat(run["started_at"]):
            raise ValueError("Attempt precedes run start")
        if "finished_at" in row and datetime.fromisoformat(row["finished_at"]) < started:
            raise ValueError("Attempt ends before it starts")
        rawpath = run_dir / "raw" / f"{cid}__{index}.json"
        requestpath = rawpath.with_suffix(".request.json")
        if requestpath.exists():
            payload = evidence.load(requestpath)
            expected_payload = {"model": model, "prompt": case["official_prompt"], "config": EXPECTED_CONFIG, "response_path": str(rawpath)}
            if payload != expected_payload:
                raise ValueError("Saved request payload identity/prompt/config drift")
        elif row["status"] == "SUCCESS":
            raise ValueError("Successful request has no saved request payload")
        raw = evidence.load(rawpath) if rawpath.exists() else None
        if "response_path" in row:
            if evidence.path(row["response_path"]) != rawpath or raw is None:
                raise ValueError("Attempt response path identity mismatch")
            evidence.check_hash(rawpath, row["response_sha256"])
        if row["status"] == "SUCCESS":
            if raw is None or "response_sha256" not in row:
                raise ValueError("Successful attempt lacks bound raw evidence")
            verify_success(model, row, raw)
        grouped[(model, audit_id)].append(row)
        raw_by_attempt[(model, audit_id, index)] = raw
        all_records.append(row)
    # Bind every raw/request file, including any terminal evidence not used as a verdict.
    for path in raw_paths:
        evidence.read(path)
        known = False
        for model, audit_id in grouped:
            cid = sha(model + "|" + audit_id)[:24]
            if any(path.name in {f"{cid}__{r['attempt']}.json", f"{cid}__{r['attempt']}.request.json"} for r in grouped[(model, audit_id)]):
                known = True
                break
        if not known:
            raise ValueError("Orphan raw/request file has no durable attempt identity")
    successes = {}
    for key, rows in grouped.items():
        rows.sort(key=lambda row: row["attempt"])
        if [row["attempt"] for row in rows] != list(range(1, len(rows) + 1)) or len(rows) > 2:
            raise ValueError("Missing/out-of-order attempt sequence")
        for index, row in enumerate(rows):
            if row["status"] in {"SUCCESS", "STARTED"} and index != len(rows) - 1:
                raise ValueError("Attempt exists after substantive success or unknown request")
            if row["status"] == "SUCCESS":
                successes[key] = row
    errors = [row for row in all_records if row["status"] != "SUCCESS"]
    error_keys = {(row["model"], row["audit_id"]) for row in errors}
    stop = status.get("stop") or {}
    stop_keys = set()
    for item in stop.get("errors", []):
        key = (item["model"], item["audit_id"])
        if key[0] not in MODELS or (item["phase"], key[1]) not in cases:
            raise ValueError("Stop error identifies an unknown request")
        stop_keys.add(key)
    unresolved = (error_keys | stop_keys) - set(successes)
    recorded_errors = evidence.jsonl(run_dir / "errors.jsonl")
    expected_errors = [{**row, "recovered": (row["model"], row["audit_id"]) in successes} for row in errors]
    if sorted(map(canonical, recorded_errors)) != sorted(map(canonical, expected_errors)):
        raise ValueError("errors.jsonl does not preserve attempt/recovery evidence")
    cal_successes = [row for row in successes.values() if row["phase"] == "calibration"]
    bench_successes = [row for row in successes.values() if row["phase"] == "benchmark"]
    expected_counts = {"n_attempts": len(all_records), "n_error_attempts": len(errors), "n_unresolved_requests": len(unresolved),
                       "n_calibration_success": len(cal_successes), "n_calibration_expected": 16,
                       "n_benchmark_success": len(bench_successes), "n_benchmark_expected": 2 * n, "sample_size": n}
    if any(status.get(key) != value for key, value in expected_counts.items()):
        raise ValueError("Status coverage/error counts disagree with durable attempts")
    completed_controls = []
    wrong_controls = []
    for audit_id, case in controls.items():
        for model in MODELS:
            if (model, audit_id) in successes:
                row = successes[(model, audit_id)]
                item = {"audit_id": audit_id, "model": model, "expected": case["expected"], "verdict": row["verdict"], "matches_expected": row["verdict"] == case["expected"]}
                completed_controls.append(item)
                if not item["matches_expected"]:
                    wrong_controls.append(item)
    calibration_passed = len(completed_controls) == 16 and not wrong_controls
    benchmark_attempts = [row for row in all_records if row["phase"] == "benchmark"]
    if benchmark_attempts and not calibration_passed:
        raise ValueError("Benchmark request was dispatched without all calibration gates passing")
    state = status["status"]
    if state not in {"STOPPED_CALIBRATION_FAIL", "STOPPED_TECHNICAL_STOP", "COMPLETE", "CALIBRATION_PASS", "PARTIAL_SLICE"}:
        raise ValueError("Unrecognized/nonterminal analysis status")
    if state == "STOPPED_CALIBRATION_FAIL":
        if not wrong_controls or benchmark_attempts or stop.get("kind") != "CALIBRATION_FAIL":
            raise ValueError("Calibration-fail terminal state contradicts evidence")
    if state == "CALIBRATION_PASS" and not calibration_passed:
        raise ValueError("Calibration-pass terminal state contradicts evidence")
    if state == "COMPLETE" and (not calibration_passed or len(bench_successes) != 2 * n or unresolved):
        raise ValueError("COMPLETE requires all verified calibration and benchmark successes")
    scientific = state == "COMPLETE"
    decision_tables, review_cases, disagreements = None, [], []
    if scientific:
        decision_tables = {}
        for stratum in ("D", "P", "N"):
            ids = [audit_id for audit_id in order if sealed[audit_id]["stratum"] == stratum]
            cells = Counter()
            for audit_id in ids:
                glm = successes[(MODELS[0], audit_id)]["verdict"]
                m3 = successes[(MODELS[1], audit_id)]["verdict"]
                cell = "both_yes" if glm and m3 else "both_no" if not glm and not m3 else "glm_yes_m3_no" if glm else "glm_no_m3_yes"
                cells[cell] += 1
                if glm != m3:
                    disagreements.append(audit_id)
                    review_cases.append({**by_id[audit_id], "selection_metadata": sealed[audit_id],
                                         "independent_verdicts": {MODELS[0]: glm, MODELS[1]: m3},
                                         "disposition": "Unresolved reference-based disagreement; neither model is ground truth"})
            decision_tables[stratum] = {"n_selected_qids": len(ids), "n_complete_pairs": len(ids),
                                       **{cell: {"numerator": cells[cell], "denominator": len(ids)} for cell in ("both_yes", "glm_yes_m3_no", "glm_no_m3_yes", "both_no")}}
    errors_public = []
    for row in errors:
        raw = raw_by_attempt[(row["model"], row["audit_id"], row["attempt"])]
        errors_public.append({"audit_id": row["audit_id"], "model": row["model"], "phase": row["phase"], "attempt": row["attempt"],
                              "status": row["status"], "reason": public_error_reason(row, raw),
                              "recovered": (row["model"], row["audit_id"]) in successes})
    after_inventory = [str(path.relative_to(root)) for path in sorted((run_dir / "attempts").glob("*.json")) + sorted(p for p in (run_dir / "raw").glob("*") if p.is_file())]
    if before_inventory != after_inventory:
        raise ValueError("Attempt/raw inventory changed during analysis")
    output = {
        "analysis_id": "co-check-blind-reference-audit-analysis-v1", "run_status": state, "fingerprint": fingerprint,
        "protocol_sha256": prepared["protocol_sha256"], "n_selected": n, "n_benchmark_success": len(bench_successes),
        "n_benchmark_attempts": len(benchmark_attempts), "n_benchmark_expected": 2 * n,
        "calibration": {"passed": calibration_passed, "n_required": 16, "n_success": len(completed_controls),
                        "n_wrong_well_formed": len(wrong_controls), "completed_controls": completed_controls,
                        "status": "PASS" if calibration_passed else "SUBSTANTIVE_GATE_FAIL" if wrong_controls else "INCOMPLETE_TECHNICAL_STOP"},
        "errors": {"n_attempts": len(all_records), "n_error_attempts": len(errors),
                   "n_recovered_error_attempts": sum(row["recovered"] for row in errors_public),
                   "n_unresolved_requests": len(unresolved), "attempts": errors_public},
        "decision_tables": decision_tables, "disagreement_audit_ids": disagreements,
        "interpretation": "Enriched diagnostic conditional on preserved short answers; selected strata only, no global judge error or replacement matrix accuracy; agreement is not ground truth." if scientific else "Calibration/technical coverage only. No completed benchmark inference or D/P/N decision table; prepared cases remain unevaluated or incomplete.",
        "scientific_sample_summary_available": scientific, "model_calls_by_analysis": 0, "n_error_offline_integrity": 0,
        "original_matrix_changed": False, "b2_validation": "NOT_EVALUATED",
        "inputs": evidence.finish(),
        "validation": {"frozen_source_hashes": True, "attempt_request_identity": True, "raw_sdk_content_and_boolean_verdict": True,
                       "calibration_gate_before_benchmark": True, "status_and_error_accounting": True, "input_inventory_unchanged": True},
    }
    return output, review_cases


def report(result: dict) -> str:
    lines = ["# Co-check blinded audit: offline result", "", f"- Run status: `{result['run_status']}`.",
             f"- Prepared sample: {result['n_selected']} unique qids; benchmark successes {result['n_benchmark_success']}/{result['n_benchmark_expected']}; benchmark attempts {result['n_benchmark_attempts']}.",
             f"- Calibration: {result['calibration']['n_success']}/16 verified responses, {result['calibration']['n_wrong_well_formed']} wrong well-formed control verdicts; status `{result['calibration']['status']}`.",
             f"- Attempts: {result['errors']['n_attempts']}; technical error attempts {result['errors']['n_error_attempts']}, recovered errors {result['errors']['n_recovered_error_attempts']}, unresolved requests {result['errors']['n_unresolved_requests']}.", "",
             "## Completed calibration controls", "", "| Control | Model | Expected | Observed | Matches expected |", "|---|---|---|---|---|"]
    for row in result["calibration"]["completed_controls"]:
        lines.append(f"| {row['audit_id']} | {row['model']} | {'yes' if row['expected'] else 'no'} | {'yes' if row['verdict'] else 'no'} | {row['matches_expected']} |")
    if not result["calibration"]["completed_controls"]:
        lines.append("| — | — | — | no verified response | — |")
    if result["errors"]["attempts"]:
        lines += ["", "## Technical stop evidence", "", "| Audit ID | Model | Attempt | Reason | Recovered |", "|---|---|---:|---|---|"]
        for row in result["errors"]["attempts"]:
            lines.append(f"| {row['audit_id']} | {row['model']} | {row['attempt']} | {row['reason']} | {row['recovered']} |")
    if result["decision_tables"] is not None:
        lines += ["", "## Selected-stratum model agreement", "", "| Stratum | Both yes | GLM yes / M3 no | GLM no / M3 yes | Both no |", "|---|---:|---:|---:|---:|"]
        for stratum, table in result["decision_tables"].items():
            values = [f"{table[cell]['numerator']}/{table[cell]['denominator']}" for cell in ("both_yes", "glm_yes_m3_no", "glm_no_m3_yes", "both_no")]
            lines.append("| " + stratum + " | " + " | ".join(values) + " |")
        lines += ["", "Model disagreement audit IDs: " + (", ".join(result["disagreement_audit_ids"]) or "none") + "."]
    else:
        lines += ["", f"No D/P/N result table is produced. Calibration is not passed unless all 16 required responses match their controls. A technical stop is not evidence of semantic failure; the prepared {result['n_selected']}-case audit cannot be interpreted as completed."]
    lines += ["", result["interpretation"], "", "This offline analysis issued no API requests, changed no historical answer/score, and does not validate B2. Raw evidence retains provider details; this report exposes only sanitized error categories."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Verify local evidence and print coverage without writing analysis")
    args = parser.parse_args()
    result, review_cases = analyze_run(ROOT, RUN)
    if args.dry_run:
        print(canonical({"status": "DRY_RUN_VERIFIED", "run_status": result["run_status"], "n_benchmark_success": result["n_benchmark_success"], "model_calls": 0}))
        return
    out = RUN / "analysis"
    if out.exists() and any(out.iterdir()):
        raise ValueError("Analysis snapshot exists; do not overwrite frozen evidence")
    result["analysis_created_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["environment"] = {"python": sys.version, "platform": platform.platform()}
    result["analysis_sources"] = [{"path": str(path.relative_to(ROOT)), "sha256": file_sha(path)} for path in (SCRIPT, TEST)]
    out.mkdir(parents=True, exist_ok=True)
    review_text = "".join(canonical(row) + "\n" for row in review_cases)
    (out / "review_cases.jsonl").write_text(review_text)
    result["review_cases_artifact"] = {"path": str((out / "review_cases.jsonl").relative_to(ROOT)), "sha256": sha(review_text), "n_cases": len(review_cases)}
    (out / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (out / "RESULTS.md").write_text(report(result))
    manifest = {"analysis_id": result["analysis_id"], "run_status": result["run_status"], "fingerprint": result["fingerprint"],
                "inputs": result["inputs"] + result["analysis_sources"],
                "artifacts": [{"path": str((out / name).relative_to(ROOT)), "sha256": file_sha(out / name)} for name in ("analysis.json", "RESULTS.md", "review_cases.jsonl")]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(report(result))


if __name__ == "__main__":
    main()
