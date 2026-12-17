"""Report legacy session-summary omissions without changing stores or outcomes."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/full_500/summary_input_audit_v1"


def inspect_store(store: dict) -> dict:
    expected, summarized = int(store["n_sessions"]), int(store["n_summarized"])
    if summarized != len(store["canonical"]) or not 0 <= summarized <= expected:
        raise ValueError("Invalid summary coverage metadata")
    return {"question_id": store["question_id"], "n_sessions": expected,
            "n_summarized": summarized, "n_missing_session_summaries": expected - summarized}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assert inspect_store({"question_id": "complete", "n_sessions": 2, "n_summarized": 2, "canonical": [{}, {}]})["n_missing_session_summaries"] == 0
    assert inspect_store({"question_id": "missing", "n_sessions": 3, "n_summarized": 2, "canonical": [{}, {}]})["n_missing_session_summaries"] == 1
    sources, rows = [], []
    for path in sorted((ROOT / "results/full_500/stores_ss").glob("*.json")):
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path)})
        rows.append(inspect_store(json.loads(path.read_text())))
    if len(rows) != 500 or len({r["question_id"] for r in rows}) != 500:
        raise ValueError("Expected 500 unique legacy summary stores")
    missing = [r for r in rows if r["n_missing_session_summaries"]]
    for path in (Path(__file__).resolve(), ROOT / "results/full_500/scripts/build_session_summary.py",
                 ROOT / "results/full_500/scripts/qa_ss.py"):
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path)})
    result = {
        "analysis_id": "paper-a-legacy-summary-input-audit-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "post_hoc": True, "model_calls": 0, "n_error_offline_analysis": 0,
        "n_stores": len(rows), "n_stores_missing_session_summaries": len(missing),
        "n_missing_session_summaries": sum(r["n_missing_session_summaries"] for r in missing),
        "n_sessions_expected": sum(r["n_sessions"] for r in rows),
        "n_sessions_summarized": sum(r["n_summarized"] for r in rows),
        "affected_stores": missing, "inputs": sources,
        "scope": "Counts saved construction omissions, not new API failures. Missing session identities and causes are not inferred from the count metadata. Frozen stores and QA remain unchanged.",
        "construction_contract": {"input_turn_max_characters": 500,
                                  "prompt_token_target": 60,
                                  "implemented_max_whitespace_words": 80,
                                  "prompt_token_target_is_hard_limit": False},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "errors.jsonl").write_text("".join(json.dumps({"kind": "legacy_missing_session_summary", **r}) + "\n" for r in missing))
    print(json.dumps({k: result[k] for k in ("n_stores", "n_stores_missing_session_summaries", "n_missing_session_summaries", "n_error_offline_analysis")}))


if __name__ == "__main__":
    main()
