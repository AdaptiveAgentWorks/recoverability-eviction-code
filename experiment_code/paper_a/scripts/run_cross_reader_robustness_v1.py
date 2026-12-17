#!/usr/bin/env python3
"""Run the preregistered Paper A cross-reader robustness matrix.

The method path sees only frozen stores, B2 scores, and the question at QA time.
Gold answers are passed only to the separate official judge stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import wp_common as wp  # noqa: E402


PROTOCOL = "paper_a_cross_reader_robustness_v1"
QA_MODEL = "MiniMax-M3"
JUDGE_MODEL = "MiniMax-M2.7-highspeed"
TEMPERATURE = 0.0
QA_MAX_TOKENS = 500
JUDGE_MAX_TOKENS = 2048
SAMPLE_PATH = ROOT / "paper_a/cross_reader_sample_v1.json"
STORE_DIR = ROOT / "results/full_500/stores"
SCORES_PATH = ROOT / "results/full_500/probe_b2/scores_b2.json"
FC_PREDICTIONS = ROOT / "results/full_context_minimax/predictions.jsonl"
FC_SUMMARY = ROOT / "results/full_context_minimax/summary.json"
DEFAULT_OUTPUT = ROOT / "results/paper_a_cross_reader_v1"
BUDGETS = (0.75, 0.50)
SEEDS = (0, 1, 2)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--question-id", action="append", default=[])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-max-rpm", type=int, default=20)
    parser.add_argument("--api-concurrency", type=int, default=6)
    return parser.parse_args()


class RateLimiter:
    def __init__(self, rpm: int) -> None:
        self.limit = max(1, rpm)
        self.events: deque[float] = deque()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.events and now - self.events[0] >= 60:
                    self.events.popleft()
                if len(self.events) < self.limit:
                    self.events.append(now)
                    return
                wait = max(0.05, 60 - (now - self.events[0]))
            time.sleep(min(wait, 1.0))


_KEY_LOCK = threading.Lock()
_ACTIVE_KEY = "minimax"


def provider_client() -> OpenAI:
    with _KEY_LOCK:
        key_name = _ACTIVE_KEY
    return OpenAI(
        base_url=wp.MINIMAX_BASE,
        api_key=wp.load_keys()[key_name],
        timeout=300,
        max_retries=0,
        http_client=httpx.Client(trust_env=False, timeout=300),
    )


def rotate_provider_key() -> bool:
    global _ACTIVE_KEY
    keys = wp.load_keys()
    with _KEY_LOCK:
        other = "minimax_2" if _ACTIVE_KEY == "minimax" else "minimax"
        if other not in keys:
            return False
        _ACTIVE_KEY = other
        return True


def load_inputs() -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    sample = json.loads(SAMPLE_PATH.read_text())
    if sample["sample_size"] != 100 or sample["outcome_fields_read"] != []:
        raise RuntimeError("Frozen sample contract mismatch")
    qids = sample["question_ids"]
    qid_hash = sha256_bytes(json.dumps(qids, separators=(",", ":")).encode())
    if qid_hash != sample["question_ids_sha256"]:
        raise RuntimeError("Frozen qid-list hash mismatch")

    records = wp.load_longmemeval()
    if any(qid not in records for qid in qids):
        raise RuntimeError("Frozen sample contains unknown question IDs")
    if any(qid.endswith("_abs") for qid in qids):
        raise RuntimeError("Frozen cross-reader sample must contain answerable questions only")

    stores: dict[str, dict[str, Any]] = {}
    for qid in qids:
        path = STORE_DIR / f"{qid}.json"
        stores[qid] = json.loads(path.read_text())
    scores = json.loads(SCORES_PATH.read_text())
    return sample, records, scores, stores


def irr_map(qid: str, stores: dict[str, dict[str, Any]], scores: dict[str, Any]) -> dict[str, float]:
    canonical = stores[qid]["canonical"]
    raw = scores.get(qid)
    if isinstance(raw, dict):
        return {m["memory_fact_id"]: float(raw.get(m["memory_fact_id"], 1.0)) for m in canonical}
    if isinstance(raw, list):
        return {
            m["memory_fact_id"]: float(raw[index]) if index < len(raw) else 1.0
            for index, m in enumerate(canonical)
        }
    raise RuntimeError(f"Missing B2 scores for {qid}")


def keep_set(
    qid: str,
    mode: str,
    budget: float,
    seed: int,
    stores: dict[str, dict[str, Any]],
    scores: dict[str, Any],
) -> set[int]:
    canonical = stores[qid]["canonical"]
    n_items = len(canonical)
    if mode == "allstore":
        return set(range(n_items))
    n_keep = max(1, round(n_items * budget))
    if mode == "safe_first":
        mapping = irr_map(qid, stores, scores)
        safe = [i for i, item in enumerate(canonical) if mapping[item["memory_fact_id"]] == 0]
        non_safe = [i for i, item in enumerate(canonical) if mapping[item["memory_fact_id"]] > 0]
        rng = random.Random(f"sr:{seed}:{qid}")
        rng.shuffle(safe)
        rng.shuffle(non_safe)
        return set(range(n_items)) - set((safe + non_safe)[: n_items - n_keep])
    if mode == "random":
        rng = random.Random(f"r:{seed}:{qid}")
        return set(sorted(range(n_items), key=lambda _: rng.random())[:n_keep])
    raise ValueError(f"Unsupported policy mode: {mode}")


def render_store(qid: str, keep: set[int], stores: dict[str, dict[str, Any]]) -> str:
    canonical = stores[qid]["canonical"]
    rows = []
    for index in sorted(keep):
        memory = canonical[index]
        mentions = (memory.get("time_info") or {}).get("mention_times") or ["?"]
        rows.append(f"- [{mentions[0]}] {memory['memory_text']}")
    return "\n".join(rows)


def build_configs(qids: list[str]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for qid in qids:
        for mode in ("safe_first", "random"):
            for budget in BUDGETS:
                for seed in SEEDS:
                    configs.append({"question_id": qid, "mode": mode, "budget": budget, "seed": seed})
        configs.append({"question_id": qid, "mode": "allstore", "budget": 1.0, "seed": 0})
        configs.append({"question_id": qid, "mode": "none", "budget": 0.0, "seed": 0})
    return configs


def config_key(config: dict[str, Any]) -> str:
    return f"{config['question_id']}__{config['mode']}__{config['budget']:.2f}__{config['seed']}"


def config_id(config: dict[str, Any]) -> str:
    return sha256_bytes(config_key(config).encode())[:24]


def selected_configs(configs: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.question_id:
        wanted = set(args.question_id)
        configs = [config for config in configs if config["question_id"] in wanted]
    if args.start:
        configs = configs[args.start :]
    if args.limit is not None:
        configs = configs[: args.limit]
    return configs


def source_hashes() -> dict[str, str]:
    sources = [
        SAMPLE_PATH,
        SCORES_PATH,
        FC_PREDICTIONS,
        FC_SUMMARY,
        ROOT / "experiments/wp_common.py",
        ROOT / "results/full_500/scripts/qa_rows.py",
        Path(__file__).resolve(),
    ]
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in sources}


def build_manifest(args: argparse.Namespace, sample: dict[str, Any], configs: list[dict[str, Any]]) -> dict[str, Any]:
    frozen = {
        "protocol": PROTOCOL,
        "qa_model": QA_MODEL,
        "judge_model": JUDGE_MODEL,
        "temperature": TEMPERATURE,
        "qa_max_completion_tokens": QA_MAX_TOKENS,
        "judge_max_completion_tokens": JUDGE_MAX_TOKENS,
        "sample_qids_sha256": sample["question_ids_sha256"],
        "source_hashes": source_hashes(),
        "api_max_rpm": args.api_max_rpm,
        "api_concurrency": args.api_concurrency,
        "config_keys": [config_key(config) for config in configs],
    }
    return {
        "manifest_version": PROTOCOL,
        "created_at": utc_now(),
        "frozen": frozen,
        "fingerprint": sha256_bytes(canonical_json(frozen).encode()),
        "planned_new_rows": len(configs),
        "planned_reused_full_context_rows": sample["sample_size"],
        "planned_new_api_calls_without_retry": len(configs) * 2,
        "dry_run": args.dry_run,
    }


def context_for(
    config: dict[str, Any],
    stores: dict[str, dict[str, Any]],
    scores: dict[str, Any],
) -> tuple[str, int, int]:
    qid = config["question_id"]
    if config["mode"] == "none":
        return "", 0, stores[qid]["n_canonical"]
    keep = keep_set(qid, config["mode"], config["budget"], config["seed"], stores, scores)
    return render_store(qid, keep, stores), len(keep), stores[qid]["n_canonical"]


def parse_response_content(response: Any) -> tuple[str, dict[str, Any] | None]:
    message = response.choices[0].message
    content = (message.content or "").strip()
    usage = response.usage.model_dump() if getattr(response, "usage", None) is not None else None
    return content, usage


def api_call_once(
    *, model: str, prompt: str, max_tokens: int, stage: str, limiter: RateLimiter
) -> tuple[str, dict[str, Any] | None]:
    limiter.acquire()
    client = provider_client()
    extra = {"thinking": {"type": "disabled"}} if stage == "qa" else {"reasoning_split": True}
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_completion_tokens=max_tokens,
        extra_body=extra,
    )
    content, usage = parse_response_content(response)
    if not content:
        raise RuntimeError(f"EMPTY_{stage.upper()}_CONTENT")
    if stage == "qa" and "<think>" in content.lower():
        raise RuntimeError("M3_THINKING_NOT_DISABLED")
    return content, usage


def call_with_attempts(
    *,
    stage: str,
    model: str,
    prompt: str,
    max_tokens: int,
    attempt_dir: Path,
    cid: str,
    identity: dict[str, Any],
    limiter: RateLimiter,
) -> tuple[str, dict[str, Any] | None]:
    prompt_sha = sha256_bytes(prompt.encode())
    prior = sorted(attempt_dir.glob(f"{cid}__{stage}__*.json"))
    for path in prior:
        row = json.loads(path.read_text())
        for key, expected in identity.items():
            if row.get(key) != expected:
                raise RuntimeError(f"Attempt identity mismatch {path}: {key}")
        if row.get("prompt_sha256") != prompt_sha:
            raise RuntimeError(f"Attempt prompt mismatch {path}")
        if row.get("status") == "SUCCESS":
            return row["content"], row.get("usage")

    next_attempt = len(prior) + 1
    if next_attempt > 2:
        raise RuntimeError(f"RETRY_EXHAUSTED_{stage.upper()}")
    last_error: Exception | None = None
    while next_attempt <= 2:
        path = attempt_dir / f"{cid}__{stage}__{next_attempt}.json"
        started = {
            **identity,
            "stage": stage,
            "attempt": next_attempt,
            "model": model,
            "prompt_sha256": prompt_sha,
            "started_at": utc_now(),
            "status": "STARTED",
        }
        atomic_json(path, started)
        try:
            content, usage = api_call_once(
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                stage=stage,
                limiter=limiter,
            )
            if stage == "judge":
                wp.parse_judge_label(content)
        except Exception as exc:  # explicit, bounded exact retry
            last_error = exc
            if "429" in str(exc) or "rate_limit" in str(exc).lower():
                rotate_provider_key()
            atomic_json(
                path,
                {
                    **started,
                    "finished_at": utc_now(),
                    "status": "ERROR",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                },
            )
            next_attempt += 1
            continue
        atomic_json(
            path,
            {
                **started,
                "finished_at": utc_now(),
                "status": "SUCCESS",
                "content": content,
                "content_sha256": sha256_bytes(content.encode()),
                "usage": usage,
            },
        )
        return content, usage
    assert last_error is not None
    raise RuntimeError(f"RETRY_EXHAUSTED_{stage.upper()}: {last_error}")


def run_config(
    config: dict[str, Any],
    *,
    output_dir: Path,
    fingerprint: str,
    records: dict[str, dict[str, Any]],
    stores: dict[str, dict[str, Any]],
    scores: dict[str, Any],
    limiter: RateLimiter,
) -> dict[str, Any]:
    cid = config_id(config)
    row_path = output_dir / "rows" / f"{cid}.json"
    if row_path.exists():
        row = json.loads(row_path.read_text())
        if row.get("fingerprint") != fingerprint or row.get("config") != config:
            raise RuntimeError(f"Cached row mismatch: {row_path}")
        return row

    record = wp.make_record(config["question_id"], records)
    context, n_keep, n_canonical = context_for(config, stores, scores)
    qa_prompt = wp.build_qa_prompt(context, record["question_date"], record["question"])
    identity = {
        "fingerprint": fingerprint,
        "config_id": cid,
        "config": config,
    }
    qa_content, qa_usage = call_with_attempts(
        stage="qa",
        model=QA_MODEL,
        prompt=qa_prompt,
        max_tokens=QA_MAX_TOKENS,
        attempt_dir=output_dir / "attempts",
        cid=cid,
        identity=identity,
        limiter=limiter,
    )
    judge_prompt = wp.get_anscheck_prompt(
        record["question_type"],
        record["question"],
        str(record["answer"]),
        qa_content,
        False,
    )
    judge_content, judge_usage = call_with_attempts(
        stage="judge",
        model=JUDGE_MODEL,
        prompt=judge_prompt,
        max_tokens=JUDGE_MAX_TOKENS,
        attempt_dir=output_dir / "attempts",
        cid=cid,
        identity=identity,
        limiter=limiter,
    )
    row = {
        "row_version": PROTOCOL,
        "fingerprint": fingerprint,
        "config_id": cid,
        "config": config,
        "question_type": record["question_type"],
        "is_abstention": False,
        "n_keep": n_keep,
        "n_canonical": n_canonical,
        "context_sha256": sha256_bytes(context.encode()),
        "qa_prompt_sha256": sha256_bytes(qa_prompt.encode()),
        "hypothesis": qa_content,
        "qa_usage": qa_usage,
        "judge_raw": judge_content,
        "judge": wp.parse_judge_label(judge_content),
        "judge_usage": judge_usage,
        "completed_at": utc_now(),
    }
    atomic_json(row_path, row)
    return row


def validate_reused_full_context(sample: dict[str, Any]) -> list[dict[str, Any]]:
    summary = json.loads(FC_SUMMARY.read_text())
    if summary["model_qa"] != QA_MODEL or summary["model_judge"] != JUDGE_MODEL:
        raise RuntimeError("Full-context model mismatch")
    config = summary["config"]
    expected = {
        "temperature": 0.0,
        "history_format": "nl",
        "useronly": False,
        "cot": False,
        "qa_max_completion_tokens": 500,
        "judge_max_completion_tokens": 2048,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Full-context protocol mismatch")
    wanted = set(sample["question_ids"])
    rows = [json.loads(line) for line in FC_PREDICTIONS.read_text().splitlines() if line.strip()]
    selected = [row for row in rows if row["question_id"] in wanted]
    if len(selected) != 100 or {row["question_id"] for row in selected} != wanted:
        raise RuntimeError("Full-context reuse coverage mismatch")
    return selected


def write_dry_run(
    args: argparse.Namespace,
    output_dir: Path,
    manifest: dict[str, Any],
    configs: list[dict[str, Any]],
    records: dict[str, dict[str, Any]],
    stores: dict[str, dict[str, Any]],
    scores: dict[str, Any],
) -> None:
    lengths = []
    context_lengths = []
    for config in configs:
        record = wp.make_record(config["question_id"], records)
        context, _, _ = context_for(config, stores, scores)
        prompt = wp.build_qa_prompt(context, record["question_date"], record["question"])
        lengths.append(len(prompt.encode()))
        context_lengths.append(wp.n_tokens(context))
        if str(record["answer"]) in prompt and record["answer"]:
            # This is only a collision warning; the answer may naturally occur in history.
            pass
    reused = validate_reused_full_context(json.loads(SAMPLE_PATH.read_text()))
    report = {
        "status": "DRY_RUN_PASS_ZERO_API",
        "fingerprint": manifest["fingerprint"],
        "n_new_rows": len(configs),
        "n_reused_full_context_rows": len(reused),
        "new_api_calls_without_retry": len(configs) * 2,
        "qa_prompt_bytes": {"min": min(lengths), "max": max(lengths)},
        "context_tokens": {"min": min(context_lengths), "max": max(context_lengths)},
        "models": {"reader": QA_MODEL, "judge": JUDGE_MODEL},
        "oracle_boundary": "Gold answer is absent from QA prompt construction code path and used only by judge.",
    }
    atomic_json(output_dir / "dry_run.json", report)
    print(json.dumps(report, indent=2))


def main() -> None:
    args = parse_args()
    if args.api_max_rpm <= 0 or args.api_concurrency <= 0:
        raise SystemExit("API rate and concurrency must be positive")
    sample, records, scores, stores = load_inputs()
    configs = selected_configs(build_configs(sample["question_ids"]), args)
    if not configs:
        raise SystemExit("No configurations selected")
    manifest = build_manifest(args, sample, configs)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        if prior["fingerprint"] != manifest["fingerprint"]:
            raise SystemExit("Existing output fingerprint mismatch; use a fresh namespace")
        manifest = prior
    else:
        atomic_json(manifest_path, manifest)

    if args.dry_run:
        write_dry_run(args, output_dir, manifest, configs, records, stores, scores)
        return
    if not args.resume and any((output_dir / "rows").glob("*.json")):
        raise SystemExit("Existing result rows require --resume")

    reused = validate_reused_full_context(sample)
    atomic_json(
        output_dir / "full_context_reused.json",
        {
            "source_path": str(FC_PREDICTIONS.relative_to(ROOT)),
            "source_sha256": sha256_file(FC_PREDICTIONS),
            "rows": reused,
        },
    )
    limiter = RateLimiter(args.api_max_rpm)
    completed = 0
    errors: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.api_concurrency) as executor:
        futures = {
            executor.submit(
                run_config,
                config,
                output_dir=output_dir,
                fingerprint=manifest["fingerprint"],
                records=records,
                stores=stores,
                scores=scores,
                limiter=limiter,
            ): config
            for config in configs
        }
        for future in as_completed(futures):
            config = futures[future]
            try:
                future.result()
            except Exception as exc:  # every unresolved row remains explicit
                error = {
                    "config": config,
                    "config_id": config_id(config),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:2000],
                    "timestamp": utc_now(),
                }
                errors.append(error)
                atomic_json(output_dir / "errors" / f"{config_id(config)}.json", error)
            completed += 1
            if completed % 20 == 0 or completed == len(configs):
                print(f"progress {completed}/{len(configs)} unresolved={len(errors)}", flush=True)

    n_rows = len(list((output_dir / "rows").glob("*.json")))
    status = {
        "status": "RUN_COMPLETE" if n_rows == len(configs) else "RUN_INCOMPLETE",
        "fingerprint": manifest["fingerprint"],
        "planned_new_rows": len(configs),
        "completed_new_rows": n_rows,
        "unresolved_errors": len(errors),
        "reused_full_context_rows": len(reused),
        "finished_at": utc_now(),
    }
    atomic_json(output_dir / "status.json", status)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
