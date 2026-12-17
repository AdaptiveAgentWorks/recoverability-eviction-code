#!/usr/bin/env python3
"""Freeze the outcome-blind Paper A cross-reader robustness sample."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/qa_switch_deepseek/predictions.jsonl"
OUTPUT = ROOT / "paper_a/cross_reader_sample_v1.json"
SALT = "paper-a-cross-reader-v1:"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines() if line.strip()]
    answerable = sorted({row["question_id"] for row in rows if not row["is_abstention"]})
    if len(answerable) != 470:
        raise SystemExit(f"Expected 470 answerable qids, observed {len(answerable)}")

    ranked = sorted(
        answerable,
        key=lambda qid: (sha256_bytes(f"{SALT}{qid}".encode()), qid),
    )
    selected = ranked[:100]
    record = {
        "sample_version": "paper_a_cross_reader_sample_v1",
        "frozen_at": date(2026, 8, 13).isoformat(),
        "selection_rule": (
            "Filter is_abstention=false; deduplicate question_id; sort ascending by "
            "SHA256('paper-a-cross-reader-v1:' + question_id), then question_id; take 100."
        ),
        "source": {
            "path": str(SOURCE.relative_to(ROOT)),
            "sha256": sha256_bytes(SOURCE.read_bytes()),
            "n_answerable_question_ids": len(answerable),
        },
        "outcome_fields_read": [],
        "sample_size": len(selected),
        "question_ids": selected,
        "question_ids_sha256": sha256_bytes(
            json.dumps(selected, separators=(",", ":")).encode()
        ),
    }
    rendered = json.dumps(record, indent=2, ensure_ascii=True) + "\n"
    OUTPUT.write_text(rendered)
    print(
        f"Frozen {len(selected)} qids: {record['question_ids_sha256']} "
        f"from {record['source']['sha256']}"
    )


if __name__ == "__main__":
    main()
