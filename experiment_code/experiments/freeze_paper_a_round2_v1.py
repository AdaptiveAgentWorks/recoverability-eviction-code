#!/usr/bin/env python3
"""Create the round-two evidence manifest once, then verify it read-only.

Default verification binds the B2 input ledger and parses every record, but does
not rehash those original cache inputs. --deep-inputs explicitly adds that check.
Neither mode calls a model or writes any original evidence or manuscript file.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "results/paper_a_round2_manifest_v1.json"
BASE_MANIFEST = "results/paper_a_manifest_v2.json"
BASE_ZIP = "paper_a_overleaf_venue_neutral_20260908.zip"
NEW_ZIP = "paper_a_overleaf_venue_neutral_round2_20260908.zip"
SOURCE = "paper_a_round2_20260908"
B2 = "results/full_500/probe_b2_repair_v1"
AUDIT = "results/co_check_blind_audit_v1"
VERSION = "paper-a-round2-evidence-manifest-v1"
CHANGES = {"README_OVERLEAF.md", "appendix.tex", "sections/experimental_setup.tex",
           "sections/limitations.tex", "sections/results.tex"}
DOCUMENTS = [
    "paper_a/B2_CACHE_REPAIR_CONTRACT_V1_2026-09-08.md",
    "paper_a/CO_CHECK_BLIND_AUDIT_CONTRACT_V1_2026-09-08.md",
    "paper_a/B2_CACHE_REPAIR_REVIEW_2026-09-08.md",
    "paper_a/CO_CHECK_AUDIT_PREFLIGHT_REVIEW_2026-09-08.md",
    "paper_a/ROUND2_MANUSCRIPT_REVIEW_2026-09-08.md",
    "paper_a/ROUND2_REVISION_REPORT_2026-09-08.md",
    f"{SOURCE}/REVISION_VALIDATION.json",
]
CODE = ["b2_cache_repair_v1.py", "test_b2_cache_repair_v1.py",
        "prepare_co_check_blind_audit_v1.py", "test_prepare_co_check_blind_audit_v1.py",
        "run_co_check_blind_audit_v1.py", "test_co_check_audit_runtime_v1.py",
        "analyze_co_check_blind_audit_v1.py", "test_analyze_co_check_blind_audit_v1.py",
        "package_paper_a_round2_v1.py", "freeze_paper_a_round2_v1.py"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def safe_repo_path(name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Invalid repository path")
    pure = PurePosixPath(name)
    if pure.is_absolute() or str(pure) != name or ".." in pure.parts:
        raise ValueError(f"Noncanonical/escaping repository path: {name}")
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or path.name in {".env", "sdk_api.md"}:
        raise ValueError(f"Out-of-scope repository path: {name}")
    return path


def record(name: str, role: str) -> dict:
    path = safe_repo_path(name)
    return {"path": name, "size_bytes": path.stat().st_size, "sha256": sha(path), "role": role}


def artifact_names() -> tuple[dict[str, str], list[str]]:
    names = {name: "round2_contract_review_or_report" for name in DOCUMENTS}
    names.update({"experiments/" + name: "round2_code" for name in CODE})
    names.update({BASE_MANIFEST: "preserved_v2_manifest", "results/verify_paper_a_manifest.py": "preserved_v2_verifier",
                  BASE_ZIP: "preserved_v2_source_zip", NEW_ZIP: "round2_source_zip",
                  f"{SOURCE}/main.pdf": "round2_pdf",
                  f"{SOURCE}/SOURCE_PACKAGE_VALIDATION.json": "round2_delivery_validation"})
    for directory in (B2, AUDIT):
        root = safe_repo_path(directory)
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name != "run.lock":
                names[str(path.relative_to(ROOT))] = "round2_evidence_artifact"
    with ZipFile(safe_repo_path(BASE_ZIP)) as archive:
        members = archive.namelist()
    if len(members) != 28 or len(set(members)) != 28:
        raise ValueError("Original source ZIP must have 28 unique members")
    for member in members:
        name = f"{SOURCE}/{member}"
        safe_repo_path(name)
        names[name] = "round2_source_member"
    for path in sorted(safe_repo_path(SOURCE).glob("*.log")):
        names[str(path.relative_to(ROOT))] = "round2_compile_log"
    for path in sorted(safe_repo_path(f"{SOURCE}/verification").rglob("*")):
        if path.is_file():
            names[str(path.relative_to(ROOT))] = "round2_verification_log"
    missing = sorted(name for name in names if not safe_repo_path(name).is_file())
    return names, missing


class Checker:
    def __init__(self):
        self.checked = {}

    def check(self, item: dict) -> None:
        name, expected = item["path"], item["sha256"]
        path = safe_repo_path(name)
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(f"Invalid SHA256: {name}")
        if name in self.checked:
            if expected != self.checked[name]:
                raise ValueError(f"Conflicting source hashes: {name}")
        else:
            if sha(path) != expected:
                raise ValueError(f"SHA256 mismatch: {name}")
            self.checked[name] = expected
        if "size_bytes" in item:
            size = item["size_bytes"]
            if type(size) is not int or size < 0 or path.stat().st_size != size:
                raise ValueError(f"Size mismatch: {name}")

    def child(self, name: str) -> int:
        data = json.loads(safe_repo_path(name).read_text())
        count = 0
        for key in ("inputs", "artifacts", "analysis_sources"):
            values = data.get(key, [])
            if isinstance(values, dict): values = values.values()
            for item in values:
                if not isinstance(item, dict) or not {"path", "sha256"} <= set(item):
                    raise ValueError(f"Malformed child evidence reference: {name}/{key}")
                self.check(item); count += 1
        return count


def verify_delivery(checker: Checker) -> dict:
    with ZipFile(safe_repo_path(BASE_ZIP)) as base, ZipFile(safe_repo_path(NEW_ZIP)) as new:
        names = base.namelist()
        if len(names) != 28 or len(set(names)) != 28 or new.namelist() != names or new.testzip() is not None:
            raise ValueError("New ZIP member coverage/order/integrity mismatch")
        changed = []
        for name in names:
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts or str(member) != name or "\\" in name:
                raise ValueError("Unsafe ZIP member name")
            current = safe_repo_path(f"{SOURCE}/{name}").read_bytes()
            if current != new.read(name):
                raise ValueError(f"ZIP member differs from reviewed source: {name}")
            if current != base.read(name): changed.append(name)
        if set(changed) != CHANGES:
            raise ValueError(f"Source changes outside exact four-TeX-plus-README whitelist: {changed}")
    package = json.loads(safe_repo_path(f"{SOURCE}/SOURCE_PACKAGE_VALIDATION.json").read_text())
    if (package["status"] != "PASS" or package["n_source_members"] != 28
            or package["standalone_compile"] != "PASS_NO_WARNINGS" or package["standalone_pdf_text_exact"] is not True):
        raise ValueError("Source-package delivery validation is incomplete")
    expected_paths = {f"{SOURCE}/{name}" for name in names}
    if {row["path"] for row in package["source_members"]} != expected_paths or len(package["source_members"]) != 28:
        raise ValueError("Package source-member manifest mismatch")
    for row in package["source_members"]: checker.check(row)
    for name, expected in ((BASE_ZIP, package["base_zip_sha256_unchanged"]), (NEW_ZIP, package["zip_sha256"]),
                           (f"{SOURCE}/main.pdf", package["pdf_sha256"]),
                           ("experiments/package_paper_a_round2_v1.py", package["script_sha256"])):
        checker.check({"path": name, "sha256": expected})
    review = json.loads(safe_repo_path(f"{SOURCE}/REVISION_VALIDATION.json").read_text())
    if (review["status"] != "PASS_MANUSCRIPT_DELIVERY_ONLY" or review["pdf_pages"] != 17
            or any(review[k] != 0 for k in ("latex_warnings", "undefined_references_or_citations", "overfull_underfull_boxes"))
            or review["source_package_members"] != 28 or set(review["source_changes_vs_v2_zip"]) != CHANGES
            or review["unchanged_primary_macros_tables_and_figures"] is not True
            or review["b2_scientific_gate"] != "NOT_PASS"):
        raise ValueError("Final manuscript validation contradicts round-two scope")
    checker.check({"path": f"{SOURCE}/main.pdf", "sha256": review["pdf_sha256"]})
    return {"zip_members_compared_to_source": 28, "changed_members": sorted(changed),
            "main_tex_macros_tables_figures_equal_v2_zip": True,
            "package_compile_and_visual_validation": "Previously recorded delivery checks hash-bound; not recompiled or visually re-reviewed by this verifier"}


def check_b2_ledger(checker: Checker, deep: bool) -> dict:
    summary = json.loads(safe_repo_path(f"{B2}/summary.json").read_text())
    ledger_name = f"{B2}/input_hashes.jsonl.gz"
    checker.check({"path": ledger_name, "sha256": summary["provenance"]["input_ledger_sha256"]})
    if summary["provenance"]["input_ledger_files"] != 281710:
        raise ValueError("Unexpected B2 input-ledger coverage")
    n = 0
    seen = set()
    with gzip.open(safe_repo_path(ledger_name), "rt") as stream:
        for line in stream:
            row = json.loads(line)
            name = row["path"]
            safe_repo_path(name)
            if name in seen or type(row["size_bytes"]) is not int or row["size_bytes"] < 0:
                raise ValueError("Duplicate or malformed B2 input-ledger record")
            if not isinstance(row["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None:
                raise ValueError("Malformed B2 input digest")
            if deep: checker.check(row)
            seen.add(name); n += 1
            if deep and n % 50000 == 0: print(f"Deep-verified {n:,} B2 source records", flush=True)
    if n != 281710: raise ValueError(f"B2 ledger count differs: {n}")
    for name, expected in summary["provenance"]["output_hashes"].items():
        checker.check({"path": f"{B2}/{name}", "sha256": expected})
    return {"path": ledger_name, "records_parsed_and_paths_validated": n,
            "source_records_rehashed_this_run": n if deep else 0,
            "scope": "Full original-input content rehash performed" if deep else "Compressed ledger digest bound; all record schemas/paths parsed; original B2 inputs not rehashed this run"}


def execute_read_only_checks() -> dict:
    old = subprocess.run([sys.executable, str(ROOT / "results/verify_paper_a_manifest.py"),
                          "--manifest", BASE_MANIFEST], cwd=ROOT, text=True, capture_output=True)
    if old.returncode != 0: raise ValueError("Preserved v2 verifier failed: " + old.stdout + old.stderr)
    lines = [line for line in old.stdout.splitlines() if line.startswith("Paper A manifest PASS: ")]
    if len(lines) != 1: raise ValueError("Unexpected preserved verifier output")
    result = json.loads(lines[0].split("Paper A manifest PASS: ", 1)[1])
    if (result["hashes"], result["containers"], result["ledger_records_checked"]) != (4936, 7, 4324):
        raise ValueError(f"Preserved v2 verification coverage changed: {result}")
    audit = subprocess.run([sys.executable, str(ROOT / "experiments/analyze_co_check_blind_audit_v1.py"),
                            "--dry-run"], cwd=ROOT, text=True, capture_output=True)
    if audit.returncode != 0: raise ValueError("Read-only blinded-audit analysis failed: " + audit.stdout + audit.stderr)
    parsed = json.loads(audit.stdout)
    if parsed != {"status": "DRY_RUN_VERIFIED", "run_status": "STOPPED_TECHNICAL_STOP", "n_benchmark_success": 0, "model_calls": 0}:
        raise ValueError(f"Unexpected co-check audit status: {parsed}")
    return {"preserved_v2": result, "co_check_read_only_analyzer": parsed}


def validate(manifest: dict, deep: bool, *, allow_missing: bool = False) -> dict:
    if manifest["manifest_version"] != VERSION: raise ValueError("Manifest version mismatch")
    names, missing = artifact_names()
    if missing:
        if allow_missing: return {"ready_to_freeze": False, "missing_files": missing}
        raise ValueError("Required round-two files are missing: " + ", ".join(missing))
    artifacts = manifest["artifacts"]
    if len(artifacts) != len({r["path"] for r in artifacts}) or {r["path"] for r in artifacts} != set(names):
        raise ValueError("Manifest omits, duplicates or unexpectedly adds round-two artifacts")
    checker = Checker()
    for row in artifacts: checker.check(row)
    checker.check(manifest["preserved_v2_manifest"])
    if manifest["preserved_v2_manifest"]["path"] != BASE_MANIFEST:
        raise ValueError("Unexpected preserved manifest path")
    nested_count = sum(checker.child(name) for name in
                       (f"{AUDIT}/prepared/manifest.json", f"{AUDIT}/analysis/manifest.json", f"{AUDIT}/analysis/analysis.json"))
    run = json.loads(safe_repo_path(f"{AUDIT}/run_manifest.json").read_text())
    if hashlib.sha256(canonical(run["frozen"]).encode()).hexdigest() != run["fingerprint"]:
        raise ValueError("Co-check run fingerprint mismatch")
    for name, expected in run["frozen"]["source_hashes"].items(): checker.check({"path": name, "sha256": expected})
    b2_summary = json.loads(safe_repo_path(f"{B2}/summary.json").read_text())
    audit_summary = json.loads(safe_repo_path(f"{AUDIT}/analysis/analysis.json").read_text())
    actual_outcomes = {"b2_complete": b2_summary["complete"], "b2_n_error": b2_summary["coverage"]["n_error"],
                       "b2_complete_stores": b2_summary["coverage"]["complete_stores"],
                       "b2_original_gate": b2_summary["original_probe_agreement_gate"]["status"],
                       "co_check_status": audit_summary["run_status"], "co_check_benchmark_attempts": audit_summary["n_benchmark_attempts"],
                       "co_check_benchmark_successes": audit_summary["n_benchmark_success"],
                       "co_check_scientific_sample_summary_available": audit_summary["scientific_sample_summary_available"]}
    if manifest["observed_outcomes"] != actual_outcomes: raise ValueError("Manifest outcomes disagree with frozen evidence")
    delivery = verify_delivery(checker)
    ledger = check_b2_ledger(checker, deep)
    subprocess_checks = execute_read_only_checks()
    return {"ready_to_freeze": True, "direct_artifacts": len(artifacts), "nested_reference_records_checked": nested_count,
            "unique_round2_or_nested_files_hashed_this_run": len(checker.checked),
            "b2_ledger": ledger, "delivery": delivery, **subprocess_checks,
            "scope": "Artifact integrity and recorded-evidence consistency; not scientific validity, restored calibration, provider authentication or submission-readiness certification"}


def build_candidate() -> dict:
    names, missing = artifact_names()
    if missing: return {"manifest_version": VERSION, "missing_files": missing}
    b2 = json.loads(safe_repo_path(f"{B2}/summary.json").read_text())
    audit = json.loads(safe_repo_path(f"{AUDIT}/analysis/analysis.json").read_text())
    return {"manifest_version": VERSION, "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "preserved_v2_manifest": record(BASE_MANIFEST, "preserved_v2_manifest"),
            "observed_outcomes": {"b2_complete": b2["complete"], "b2_n_error": b2["coverage"]["n_error"],
                "b2_complete_stores": b2["coverage"]["complete_stores"], "b2_original_gate": b2["original_probe_agreement_gate"]["status"],
                "co_check_status": audit["run_status"], "co_check_benchmark_attempts": audit["n_benchmark_attempts"],
                "co_check_benchmark_successes": audit["n_benchmark_success"],
                "co_check_scientific_sample_summary_available": audit["scientific_sample_summary_available"]},
            "artifact_scope": "Contracts, independent reviews, report/delivery validation, all round-two code, B2 and blinded-audit artifacts except run.lock, 28 manuscript source members, PDF, compile/verification logs and ZIP",
            "default_input_scope": "B2 compressed ledger hash and 281710 safe-path/schema records only; --deep-inputs is required to rehash original B2 input files",
            "artifacts": [record(name, names[name]) for name in sorted(names)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="Inspect and validate without writing the new manifest")
    parser.add_argument("--deep-inputs", action="store_true")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Alternate manifest permitted only for read-only verification, including temporary negative controls")
    args = parser.parse_args()
    path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    if args.verify:
        if not path.is_file(): raise ValueError(f"No frozen round-two manifest to verify: {path}")
        manifest = json.loads(path.read_text())
        result = validate(manifest, args.deep_inputs)
        print("Round-two manifest PASS: " + json.dumps({"manifest_sha256": sha(path), **result}, ensure_ascii=False), flush=True)
        return
    if path.resolve() != DEFAULT_MANIFEST.resolve(): raise ValueError("Only --verify accepts an alternate manifest path")
    if path.exists(): raise ValueError("Round-two manifest already exists; only --verify is permitted")
    manifest = build_candidate()
    if "missing_files" in manifest:
        if args.dry_run:
            print(json.dumps({"ready_to_freeze": False, "missing_files": manifest["missing_files"]})); return
        raise ValueError("Cannot freeze unfinished material: " + ", ".join(manifest["missing_files"]))
    result = validate(manifest, args.deep_inputs)
    if args.dry_run:
        print("Round-two dry-run PASS: " + json.dumps(result, ensure_ascii=False), flush=True); return
    manifest["verification_at_freeze"] = result
    # Exclusive create is the final action; no overwrite path exists.
    with path.open("x") as stream:
        stream.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("Round-two manifest FROZEN: " + json.dumps({"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                                                    "direct_artifacts": len(manifest["artifacts"]), "verification": result}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
