#!/usr/bin/env python3
"""Versioned, offline B2 cache repair and retained-set impact diagnostic."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/full_500"
OUT = ROOT / "probe_b2_repair_v1"
IRR = {"full": 0.0, "partial": 0.5, "none": 1.0}
SCHEMA = "b2-cache-envelope-v1"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def composite_key(channel: str, qid: str, mid: str, prompt: str) -> str:
    if channel not in ("store", "world"):
        raise RepairError("invalid_channel", detail=str(channel))
    return digest(json.dumps({"stage": "pb_" + channel, "question_id": qid,
        "key": mid if channel == "store" else mid + ":w", "model": "MiniMax-M2.7", "prompt": prompt},
        ensure_ascii=False, sort_keys=True).encode())


class RepairError(Exception):
    def __init__(self, code: str, path: str = "", detail: str = ""):
        self.code, self.path, self.detail = code, path, detail
        super().__init__(f"{code}: {path}: {detail}")


def object_json(data: bytes | str, path: Path | str) -> dict:
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise RepairError("duplicate_json_key", str(path), str(key))
            result[key] = value
        return result
    try:
        value = json.loads(data, object_pairs_hook=unique_keys)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RepairError("malformed_json", str(path), type(exc).__name__) from exc
    if not isinstance(value, dict):
        raise RepairError("non_object_json", str(path))
    return value


def verdict(value, path: Path | str) -> str:
    if not isinstance(value, str) or value not in IRR:
        raise RepairError("invalid_verdict", str(path), f"Expected exact string enum; got {type(value).__name__}")
    return value


def load_m27(cache_dir: Path, channel: str, qid: str, mid: str, prompt: str, *, read=Path.read_bytes) -> str:
    h = composite_key(channel, qid, mid, prompt)
    path = cache_dir / f"{h}.json"
    try:
        data = read(path)
    except FileNotFoundError as exc:
        raise RepairError("missing_m27", str(path)) from exc
    obj = object_json(data, path)
    expected = {"stage": "pb_" + channel, "question_id": qid,
                "key": mid if channel == "store" else mid + ":w", "prompt_sha256": h}
    if path.name != h + ".json":
        raise RepairError("m27_filename_mismatch", str(path))
    for field, value in expected.items():
        if obj.get(field) != value:
            raise RepairError("m27_metadata_mismatch", str(path), field)
    if "model" in obj and obj["model"] != "MiniMax-M2.7":
        raise RepairError("m27_metadata_mismatch", str(path), "model")
    if "temperature" in obj and (isinstance(obj["temperature"], bool)
            or not isinstance(obj["temperature"], (int, float)) or obj["temperature"] != 0.0):
        raise RepairError("m27_metadata_mismatch", str(path), "temperature")
    parsed = obj.get("json")
    if not isinstance(parsed, dict) or "recoverable" not in parsed:
        raise RepairError("missing_parsed_verdict", str(path))
    return verdict(parsed["recoverable"], path)


def load_legacy_ds(cache_dir: Path, channel: str, qid: str, mid: str, *, refused=False, read=Path.read_bytes) -> str:
    if channel not in ("store", "world"):
        raise RepairError("invalid_channel", detail=str(channel))
    path = cache_dir / f"{channel[0]}_{digest((qid + mid).encode())[:40]}.json"
    if refused:
        raise RepairError("documented_provider_refusal", str(path), "Original errors_ds.json item refusal; no partial fallback")
    try:
        data = read(path)
    except FileNotFoundError as exc:
        raise RepairError("missing_ds", str(path), "Initial partial channel requires a second-model verdict") from exc
    obj = object_json(data, path)
    if set(obj) != {"v"}:
        raise RepairError("legacy_ds_shape_mismatch", str(path), "Expected exactly {v}; no authenticated metadata is inferred")
    return verdict(obj["v"], path)


def resolve_item(qid: str, mid: str, prompts: dict, m27_dir: Path, ds_dir: Path,
                 refusals: set[tuple[str, str]], *, read=Path.read_bytes) -> tuple[dict, list[dict]]:
    channels = {}
    errors = []
    for channel in ("store", "world"):
        state = {"initial_m27": None, "final_verdict": None, "complete": False, "source": None}
        try:
            initial = load_m27(m27_dir, channel, qid, mid, prompts[channel], read=read)
            state["initial_m27"] = initial
            if initial == "partial":
                final = load_legacy_ds(ds_dir, channel, qid, mid, refused=(qid, mid) in refusals, read=read)
                state["source"] = "legacy_ds_v_only"
                state["metadata_authentication"] = "Unavailable: historical file does not bind model, prompt, temperature or response"
            else:
                final = initial
                state["source"] = "m27_exact_composite_address"
                state["metadata_authentication"] = "Composite address binds requested model/prompt; cache has no explicit temperature/response authentication"
            state.update({"final_verdict": final, "complete": True})
        except RepairError as exc:
            error = {"question_id": qid, "memory_fact_id": mid, "channel": channel,
                     "code": exc.code, "path": exc.path, "detail": exc.detail}
            errors.append(error)
            state["error_code"] = exc.code
        channels[channel] = state
    complete = not errors
    score = min(IRR[channels[c]["final_verdict"]] for c in channels) if complete else None
    return {"question_id": qid, "memory_fact_id": mid, "complete": complete,
            "completeness_definition": "Required-channel cache coverage and parse validity; not provenance authentication or scientific certification",
            "channels": channels, "score": score}, errors


def validate_future_envelope(record: dict, expected: dict, prompt: str) -> str:
    """Validate a future response envelope; never apply or synthesize it for legacy DS."""
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA:
        raise RepairError("envelope_schema_mismatch")
    if expected.get("channel") not in ("store", "world") or expected.get("stage") != "pb_" + expected["channel"]:
        raise RepairError("envelope_expected_identity_invalid")
    for field in ("channel", "stage", "question_id", "memory_fact_id", "model"):
        if not isinstance(expected.get(field), str) or not expected[field] or record.get(field) != expected[field]:
            raise RepairError("envelope_metadata_mismatch", detail=field)
    temperature = record.get("temperature")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature != expected.get("temperature")):
        raise RepairError("envelope_metadata_mismatch", detail="temperature")
    if record.get("prompt_sha256") != digest(prompt.encode()):
        raise RepairError("envelope_prompt_mismatch")
    response = record.get("response")
    if not isinstance(response, str) or record.get("response_sha256") != digest(response.encode()):
        raise RepairError("envelope_response_digest_mismatch")
    parsed = record.get("parsed")
    if not isinstance(parsed, dict) or "recoverable" not in parsed:
        raise RepairError("envelope_parsed_verdict_missing")
    value = verdict(parsed["recoverable"], "future_envelope")
    response_json = object_json(response, "future_response")
    if response_json.get("recoverable") != value:
        raise RepairError("envelope_response_verdict_mismatch")
    return value


class Ledger:
    def __init__(self):
        self.records = {}

    def read(self, path: Path) -> bytes:
        path = path.resolve()
        data = path.read_bytes()
        rel = str(path.relative_to(REPO))
        row = {"path": rel, "size_bytes": len(data), "sha256": digest(data)}
        if rel in self.records and row != self.records[rel]:
            raise RepairError("source_changed_during_read", rel)
        self.records[rel] = row
        return data

    def load(self, path: Path):
        return json.loads(self.read(path))

    def verify_unchanged(self) -> None:
        for rel, expected in self.records.items():
            data = (REPO / rel).read_bytes()
            if len(data) != expected["size_bytes"] or digest(data) != expected["sha256"]:
                raise RepairError("source_hash_changed", rel)


def inventory(path: Path) -> dict:
    rows = [(p.name, p.stat().st_size) for p in sorted(path.iterdir()) if p.is_file()]
    return {"n_files": len(rows), "size_bytes": sum(n for _, n in rows),
            "filename_size_sha256": digest(json.dumps(rows, separators=(",", ":")).encode())}


def write_gzip_jsonl(path: Path, rows) -> None:
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode())


def pure_functions(probe_source: str, qa_source: str, stores: dict, scores: dict) -> dict:
    env = {"stores": stores, "scores_raw": scores, "random": random}
    functions = [n for n in ast.parse(qa_source).body if isinstance(n, ast.FunctionDef)
                 and n.name in ("irr_map", "keep_set")]
    assert {f.name for f in functions} == {"irr_map", "keep_set"}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "frozen_qa_pure_ast", "exec"), env)
    for node in ast.parse(probe_source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("STORE_P", "WORLD_P"):
                env[node.targets[0].id] = ast.literal_eval(node.value)
    assert "STORE_P" in env and "WORLD_P" in env
    return env


def lexical_basis(texts: list[str]) -> list[list[int]]:
    tokens = [set(re.findall(r"[a-z0-9]+", t.lower())) for t in texts]
    return [sorted((j for j in range(len(texts)) if j != i),
                   key=lambda j: -len(tokens[i] & tokens[j]))[:8] for i in range(len(texts))]


def run_tests() -> dict:
    test = REPO / "experiments/test_b2_cache_repair_v1.py"
    legacy = subprocess.run([sys.executable, str(test), "--legacy-counterexample"], text=True, capture_output=True)
    assert legacy.returncode == 1 and "Legacy reconstruction fails directory-order independence" in legacy.stderr
    current = subprocess.run([sys.executable, str(test)], text=True, capture_output=True)
    assert current.returncode == 0, current.stdout + current.stderr
    return {"legacy_counterexample_expected_failure": {"returncode": legacy.returncode,
            "stdout": legacy.stdout, "stderr": legacy.stderr},
            "repaired_loader_tests": {"returncode": current.returncode, "stdout": current.stdout, "stderr": current.stderr}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tests = run_tests()
    ledger = Ledger()
    for path in (Path(__file__), REPO / "experiments/test_b2_cache_repair_v1.py",
                 REPO / "paper_a/B2_CACHE_REPAIR_CONTRACT_V1_2026-09-08.md",
                 REPO / "experiments/run_high_low_split.py"):
        ledger.read(path)
    probe_source = ledger.read(ROOT / "scripts/probe_500_b2.py").decode()
    qa_source = ledger.read(ROOT / "scripts/qa_rows.py").decode()
    frozen_scores = ledger.load(ROOT / "probe_b2/scores_b2.json")
    refusal_rows = ledger.load(ROOT / "probe_b2/errors_ds.json")
    refusals = {(r["qid"], r["mid"]) for r in refusal_rows}
    exclusions = ledger.load(ROOT / "backing_survival_v1/cache_lineage_exclusions.json")
    known_sidecar_items = {(r["question_id"], r["memory_fact_id"]) for r in exclusions["items"]}
    m27_dir, ds_dir = ROOT / "probe_b2/llm_cache", ROOT / "probe_b2/ds_cache"
    directories = [ROOT / "stores", m27_dir, ds_dir]
    inventories_before = {str(p.relative_to(REPO)): inventory(p) for p in directories}
    sidecar_paths = sorted(m27_dir.glob("*.invalid*.json"))
    for path in sidecar_paths:
        ledger.read(path)  # Hash bytes only. Never parse sidecar content or use it as a verdict.
    stores = {}
    for path in sorted((ROOT / "stores").glob("*.json")):
        raw = ledger.load(path)
        qid = raw["question_id"]
        assert path.stem == qid and qid not in stores
        assert raw["n_canonical"] == len(raw["canonical"])
        # Explicit method-only projection; no QA file, question, gold, split or outcome is loaded.
        canonical = [{"memory_fact_id": c["memory_fact_id"], "memory_text": c["memory_text"],
                      "mention_count_proxy": c.get("mention_count_proxy", 1)} for c in raw["canonical"]]
        assert all(isinstance(c["memory_fact_id"], str) and isinstance(c["memory_text"], str) for c in canonical)
        assert len({c["memory_fact_id"] for c in canonical}) == len(canonical)
        assert set(frozen_scores[qid]) == {c["memory_fact_id"] for c in canonical}
        assert all(not isinstance(v, bool) and v in IRR.values() for v in frozen_scores[qid].values())
        stores[qid] = {"canonical": canonical}
    assert len(stores) == 500 and set(stores) == set(frozen_scores)
    old_env = pure_functions(probe_source, qa_source, stores, frozen_scores)
    complete_scores = {}  # Internal only; intentionally never emitted as a score-map artifact.
    store_status = []
    score_differences = []
    known_sidecar_status = []
    errors = []
    item_counts, channel_counts = Counter(), Counter()
    items_path = OUT / "item_diagnostics.jsonl.gz"
    with items_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as item_stream:
            for qi, (qid, store) in enumerate(sorted(stores.items()), 1):
                cs = store["canonical"]
                texts = [c["memory_text"] for c in cs]
                bases = lexical_basis(texts)
                qitems, qerrors, qscore = [], [], {}
                for i, c in enumerate(cs):
                    mid = c["memory_fact_id"]
                    prompts = {"store": old_env["STORE_P"].format(t=texts[i], b="\n".join(f"- {texts[j]}" for j in bases[i])),
                               "world": old_env["WORLD_P"].format(t=texts[i])}
                    item, item_errors = resolve_item(qid, mid, prompts, m27_dir, ds_dir, refusals, read=ledger.read)
                    for error in item_errors:
                        path = Path(error["path"])
                        if path.is_absolute() and path.is_relative_to(REPO):
                            error["path"] = str(path.relative_to(REPO))
                    item["frozen_score"] = frozen_scores[qid][mid]
                    item["score_changed"] = item["score"] != item["frozen_score"] if item["complete"] else None
                    item["basis_ids_sha256"] = digest("\n".join(cs[j]["memory_fact_id"] for j in bases[i]).encode())
                    item_counts["total"] += 1
                    item_counts["complete" if item["complete"] else "unresolved"] += 1
                    for channel, state in item["channels"].items():
                        channel_counts["total"] += 1
                        channel_counts["complete" if state["complete"] else "unresolved"] += 1
                        if state["initial_m27"] is not None:
                            channel_counts["m27:" + state["initial_m27"]] += 1
                        if state["source"]:
                            channel_counts["source:" + state["source"]] += 1
                    if item["complete"]:
                        qscore[mid] = item["score"]
                    if item["score_changed"]:
                        score_differences.append({"question_id": qid, "memory_fact_id": mid,
                            "frozen_score": item["frozen_score"], "reconstructed_score": item["score"],
                            "final_channels": {k: v["final_verdict"] for k, v in item["channels"].items()},
                            "known_invalid_sidecar_item": (qid, mid) in known_sidecar_items})
                    if (qid, mid) in known_sidecar_items:
                        known_sidecar_status.append({"question_id": qid, "memory_fact_id": mid,
                            "complete": item["complete"], "frozen_score": item["frozen_score"],
                            "reconstructed_score": item["score"], "score_changed": item["score_changed"],
                            "error_codes": [r["code"] for r in item_errors]})
                    qitems.append(item); qerrors.extend(item_errors)
                complete = not qerrors
                if complete:
                    assert set(qscore) == set(frozen_scores[qid])
                    complete_scores[qid] = qscore
                for item in qitems:
                    item["store_complete"] = complete
                    item["eligible_for_diagnostic_replay"] = complete
                    item_stream.write((json.dumps(item, sort_keys=True) + "\n").encode())
                store_status.append({"question_id": qid, "n_items": len(cs), "complete": complete,
                    "quarantined": not complete, "unresolved_items": sum(not i["complete"] for i in qitems),
                    "unresolved_channels": len(qerrors), "error_codes": dict(Counter(e["code"] for e in qerrors))})
                errors.extend(qerrors)
                if qi % 50 == 0:
                    print(f"repaired {qi}/500 stores; items={item_counts['total']}; unresolved_channels={len(errors)}", flush=True)
    new_env = pure_functions(probe_source, qa_source, stores, complete_scores)
    impact_rows = []
    impact_counts = {}
    changed_qids = set()
    for qid in sorted(complete_scores):
        cs = stores[qid]["canonical"]
        for mode in ("safe_first", "random", "freq"):
            for budget in (0.75, 0.5):
                key = f"{mode}@{budget}"
                a = impact_counts.setdefault(key, {"runs": 0, "changed_runs": 0, "membership_symmetric_difference_sum": 0,
                                                  "changed_question_ids": set()})
                for seed in (0, 1, 2):
                    old = old_env["keep_set"](qid, mode, budget, seed)
                    new = new_env["keep_set"](qid, mode, budget, seed)
                    assert len(old) == len(new) == max(1, round(len(cs) * budget))
                    if mode in ("random", "freq"):
                        assert old == new, "Score-independent negative control changed"
                    added = [cs[j]["memory_fact_id"] for j in sorted(new - old)]
                    removed = [cs[j]["memory_fact_id"] for j in sorted(old - new)]
                    changed = old != new
                    row = {"question_id": qid, "mode": mode, "budget": budget, "seed": seed,
                           "n_keep": len(old), "changed": changed, "added_ids": added, "removed_ids": removed,
                           "membership_symmetric_difference": len(added) + len(removed),
                           "old_retained_ids_sha256": digest("\n".join(cs[j]["memory_fact_id"] for j in sorted(old)).encode()),
                           "new_retained_ids_sha256": digest("\n".join(cs[j]["memory_fact_id"] for j in sorted(new)).encode())}
                    impact_rows.append(row)
                    a["runs"] += 1; a["changed_runs"] += changed
                    a["membership_symmetric_difference_sum"] += row["membership_symmetric_difference"]
                    if changed:
                        a["changed_question_ids"].add(qid); changed_qids.add(qid)
    for value in impact_counts.values():
        value["changed_question_ids"] = sorted(value["changed_question_ids"])
    assert item_counts["total"] == 113478
    assert len(impact_rows) == len(complete_scores) * 18
    assert len(known_sidecar_status) == len(known_sidecar_items)
    assert channel_counts["unresolved"] == len(errors)
    inventories_after = {str(p.relative_to(REPO)): inventory(p) for p in directories}
    assert inventories_before == inventories_after, "Original source directory inventory changed"
    print(f"verifying original content hashes for {len(ledger.records)} read files", flush=True)
    ledger.verify_unchanged()
    error_path = OUT / "errors.jsonl"
    error_path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in errors))
    write_gzip_jsonl(OUT / "retained_set_impact.jsonl.gz", impact_rows)
    write_gzip_jsonl(OUT / "input_hashes.jsonl.gz", (ledger.records[k] for k in sorted(ledger.records)))
    artifacts = {"store_status.json": store_status, "score_differences.json": score_differences,
                 "known_sidecar_status.json": known_sidecar_status, "test_validation.json": tests}
    for name, value in artifacts.items():
        (OUT / name).write_text(json.dumps(value, indent=2) + "\n")
    summary = {"version": "b2_cache_repair_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "Post-experiment offline engineering correction and structural impact diagnostic",
        "complete": not errors, "usable_full_score_map_written": False,
        "experiment_status": "INCOMPLETE_UNRESOLVED_REQUIRED_CHANNELS" if errors else "CACHE_COVERAGE_COMPLETE_NOT_SCIENTIFIC_CERTIFICATION",
        "original_probe_agreement_gate": {"status": "FAIL_UNCHANGED", "observed": 0.767, "threshold": 0.80},
        "coverage": {"stores": len(stores), "items": dict(item_counts), "channels": dict(channel_counts),
                     "complete_stores": len(complete_scores), "quarantined_stores": len(stores) - len(complete_scores),
                     "complete_question_ids": sorted(complete_scores),
                     "quarantined_question_ids": sorted(set(stores) - set(complete_scores)),
                     "n_error": len(errors), "errors_by_code": dict(Counter(e["code"] for e in errors)),
                     "invalid_sidecars_inventoried_not_parsed": len(sidecar_paths)},
        "score_changes": {"n_items": len(score_differences), "question_ids": sorted({r["question_id"] for r in score_differences}),
                          "known_sidecar_disagreements": sum(r["known_invalid_sidecar_item"] for r in score_differences),
                          "known_sidecar_missing_ds": sum("missing_ds" in r["error_codes"] for r in known_sidecar_status)},
        "retained_set_impact": {"complete_stores_only": True, "runs": len(impact_rows),
            "changed_question_ids": sorted(changed_qids), "by_method_budget": impact_counts,
            "interpretation": "Same frozen pure selection code and stores, only scores changed. Membership differences do not estimate QA accuracy or semantic recovery. Three seeds for each policy include repeated deterministic frequency controls."},
        "provenance_limits": {"legacy_ds": "Only {v} exists. Valid legacy files are observed historical inputs; model/prompt/temperature/response provenance cannot be authenticated. No new envelope metadata was synthesized.",
            "m27": "Exact composite address and payload identity/parsed enum validated. Composite includes requested model and full prompt; temperature and response authentication are not explicit cache fields.",
            "completeness": "Complete means both required channels have parse-valid observed cache data, not scientific correctness or fully authenticated provenance.",
            "no_fallback": "Missing DS and documented provider refusal remain unresolved, even if the other channel is full. Entire stores are quarantined.",
            "future_envelope": SCHEMA, "oracle_boundary": "No QA data, questions, gold, split labels or outcomes loaded. Only projected canonical method fields feed prompts and retained-set replay."},
        "validation": {"legacy_order_counterexample": "EXPECTED_FAILURE_RECORDED", "repaired_fixture_tests": "PASS",
            "original_read_source_content_hashes_unchanged": len(ledger.records), "source_directory_inventories_unchanged": True,
            "exact_m27_composite_filename_loader": True, "random_and_frequency_invariance_controls": "PASS",
            "no_api_runner_imports_or_model_calls": True, "engineering_acceptance": "PASS", "full_experiment_acceptance": "NOT_PASS_UNRESOLVED" if errors else "NOT_ASSESSED"},
        "provenance": {"script_sha256": digest(Path(__file__).read_bytes()),
            "contract_sha256": ledger.records["paper_a/B2_CACHE_REPAIR_CONTRACT_V1_2026-09-08.md"]["sha256"],
            "source_inventories": inventories_before, "input_ledger_files": len(ledger.records),
            "input_ledger_sha256": digest((OUT / "input_hashes.jsonl.gz").read_bytes()),
            "output_hashes": {p.name: digest(p.read_bytes()) for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in ("summary.json", "RESULTS.md", "fatal_error.json")}}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# B2 cache repair v1", "", "Offline engineering correction; no model calls. Original stores, caches, scores and paper artifacts are unchanged.", "",
        f"Required-channel errors: **{len(errors)}** across **{len(stores)-len(complete_scores)} quarantined stores**. {len(complete_scores)}/500 stores are eligible for the structural replay. No usable complete score map was emitted.", "",
        f"The exact-address loader recovers {len(score_differences)} score differences, of which {summary['score_changes']['known_sidecar_disagreements']} belong to known invalid-sidecar items. Four previously reported sidecar missing-DS cases and original provider-refused items remain explicit errors; no first-pass partial fallback is allowed.", "",
        "Historical DS files contain only `v`: their model, prompt, temperature and response identity remain unauthenticated. Parse/coverage completeness does not certify those historical judgments. A separate strict future-envelope validator is provided; no metadata was fabricated for legacy responses.", "",
        "| Policy / budget | Complete-store runs | Changed retained sets | Changed qids | Membership symmetric-difference sum |",
        "|---|---:|---:|---:|---:|"]
    for key, value in impact_counts.items():
        lines.append(f"| {key} | {value['runs']} | {value['changed_runs']} | {len(value['changed_question_ids'])} | {value['membership_symmetric_difference_sum']} |")
    lines += ["", "All impact comparisons use the original pure `keep_set`, with identical stores/budgets/seeds and only the score input changed. Random and frequency are invariant negative controls. Changed-context QA accuracy is neither computed nor reused.", "",
        "`errors.jsonl` contains every unresolved channel; `store_status.json` identifies whole-store quarantine; `item_diagnostics.jsonl.gz` explicitly marks item/store completeness and is not a production score map. `retained_set_impact.jsonl.gz` provides added/removed item IDs and hashes. `input_hashes.jsonl.gz` binds every actual source read, including sidecar bytes inventoried without parsing as verdicts.", "",
        "Validation: legacy order dependence reproduced before implementation; repaired validity/order/metadata/enum/missing-channel/envelope fixtures pass; every original read file is SHA256-checked again after processing; source inventories are unchanged. **The original .767 vs .80 probe agreement gate remains Fail.** Engineering acceptance does not make this incomplete experiment pass.", "",
        "```bash", "PYTHONPYCACHEPREFIX=/private/tmp/wellpacked-b2-repair-pycache .venv/bin/python experiments/test_b2_cache_repair_v1.py", "PYTHONPYCACHEPREFIX=/private/tmp/wellpacked-b2-repair-pycache .venv/bin/python experiments/b2_cache_repair_v1.py", "```", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    print(json.dumps({"complete": summary["complete"], "n_error": len(errors), "complete_stores": len(complete_scores),
                      "quarantined_qids": summary["coverage"]["quarantined_question_ids"],
                      "score_changes": summary["score_changes"], "impact": impact_counts}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            print(json.dumps(run_tests(), indent=2))
        else:
            main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "fatal_error.json").write_text(json.dumps({"type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n")
        raise
