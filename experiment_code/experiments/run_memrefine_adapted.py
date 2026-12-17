"""MemRefine adapted reproduction (MR-v1) for Paper A.

This runner implements the preregistered post-construction compression core:
all-MiniLM-L6-v2 proposes the most similar unresolved pair, then a MiniMax
judge chooses delete / merge / nothing.  It never loads LongMemEval questions,
answers, split labels, essential evidence, or WellPacked probe scores.

The default command is a zero-API dry run.  A live call requires both
``--enable-api`` and an explicit ``--question-id``; ``--smoke`` merely selects
the frozen twelve-store list and is rejected with ``--enable-api`` until the
single-store gate has completed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

# Both Hugging Face downloads and the project API clients must bypass the
# workstation's optional SOCKS proxy; wp_common already uses trust_env=False.
for _proxy_var in (
    "all_proxy",
    "ALL_PROXY",
    "http_proxy",
    "HTTP_PROXY",
    "https_proxy",
    "HTTPS_PROXY",
):
    os.environ.pop(_proxy_var, None)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import wp_common as wp  # noqa: E402

BASE_PROTOCOL = REPO / "results/memrefine_adapted/mr_v1/preregistration.json"
PROTOCOL = REPO / "results/memrefine_adapted/mr_v1_1/preregistration.json"
STORE_DIR = REPO / "results/full_500/stores"
DEFAULT_OUTPUT = REPO / "results/memrefine_adapted/mr_v1_1/smoke_v1"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BUDGETS = (0.75, 0.50)
MAX_ATTEMPTS = 2
RETRYABLE = {"TRANSPORT", "RATE_LIMIT", "EMPTY", "JSON_INVALID", "SCHEMA_INVALID"}
FORBIDDEN_PROMPT_KEYS = {
    "question",
    "answer",
    "answer_session_ids",
    "question_type",
    "split",
    "essential_evidence",
    "qa_prediction",
    "probe_score",
    "mention_count_proxy",
}

JUDGE_PROMPT = """You are a memory compression assistant. Your goal is to reduce memory size while preserving information that is useful for answering future questions about the conversation.

Two memory nodes have cosine similarity {similarity}.

[Node A]
{content_a}

[Node B]
{content_b}

IMPORTANT -- Judge by FACTUAL INFORMATION VALUE, not by surface wording:
- Facts worth preserving: names, dates, events, locations, preferences, plans, opinions, personal experiences, relationships
- Low-value content: greetings (\"Hey!\", \"Good to talk\"), generic thanks (\"Thanks!\", \"Appreciate it\"), small talk, emotional filler without specific facts
- Two nodes that only differ in wording but carry the same facts -> delete one
- If both nodes are low-value (e.g. both are just greetings or generic thanks) -> delete one, don't merge

Choose one action:
1. \"delete\" -- One node is redundant OR both carry the same facts (even if worded differently). Delete the less informative one.
   -> Specify which to delete (\"a\" or \"b\"). Keep the one with more specific facts.
2. \"merge\" -- Both contain DISTINCT FACTS that would be lost if either were deleted. Combine into one.
   -> Write a merge instruction specifying which FACTS (not phrasings) from each node must be preserved.
3. \"nothing\" -- Both contain clearly distinct, important factual information. Keep both.

Bias toward \"delete\" when nodes only differ in wording. Only choose \"merge\" when there are genuinely different facts in each node.

Return JSON:
- action: \"delete\", \"merge\", or \"nothing\"
- target: \"a\" or \"b\" (which to delete; set \"a\" if not deleting)
- merge_instruction: instruction for merge LLM (set \"\" if not merging)
- reason: brief explanation"""

MERGE_PROMPT = """You are merging two memory nodes into one. Follow the instruction below.

[Merge Instruction]
{instruction}

[Node A]
{content_a}

[Node B]
{content_b}

Rules:
- Preserve all FACTS (names, dates, events, locations, preferences, plans, experiences) from both nodes
- Drop generic phrases, greetings, and emotional filler that don't carry factual content
- Keep it concise -- shorter is better as long as no facts are lost
- Maintain speaker attribution (who said what) when it matters for the fact

Return JSON:
- content: the merged memory content
- keywords: list of keywords for the merged memory"""


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def script_sha256() -> str:
    return sha256_file(Path(__file__))


def prompt_source_sha256() -> str:
    return sha256_text(JUDGE_PROMPT + "\n---MERGE---\n" + MERGE_PROMPT)


def load_protocol() -> dict[str, Any]:
    amendment = json.loads(PROTOCOL.read_text())
    obj = json.loads(BASE_PROTOCOL.read_text())
    if amendment.get("protocol_id") != "memrefine-adapted-mr-v1.1":
        raise ValueError("unexpected amendment protocol_id")
    if obj.get("protocol_id") != "memrefine-adapted-mr-v1":
        raise ValueError("unexpected protocol_id")
    if obj["adaptation"]["temperature"] != 0:
        raise ValueError("MR-v1 requires temperature=0")
    obj["protocol_id"] = amendment["protocol_id"]
    obj["parent_protocol"] = amendment["parent_protocol"]
    obj["response_format"] = amendment["response_format"]
    return obj


def load_store(qid: str) -> dict[str, Any]:
    path = STORE_DIR / f"{qid}.json"
    if not path.exists():
        raise FileNotFoundError(path)
    store = json.loads(path.read_text())
    if store.get("question_id") != qid:
        raise ValueError(f"store question_id mismatch: {path}")
    canonical = store.get("canonical")
    if not isinstance(canonical, list) or not canonical:
        raise ValueError(f"canonical store missing: {path}")
    return store


def memory_tokens(entries: Iterable[dict[str, Any]]) -> int:
    return sum(wp.n_tokens(str(entry["memory_text"])) for entry in entries)


def make_initial_entries(store: dict[str, Any]) -> list[dict[str, Any]]:
    entries = []
    for row in store["canonical"]:
        text = row.get("memory_text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty memory_text")
        entries.append(
            {
                "entry_id": str(row["memory_fact_id"]),
                "memory_text": text,
                "time_info": row.get("time_info") or {},
                "source_session_ids": sorted(set(row.get("source_session_ids") or [])),
                "source_st": sorted({tuple(x) for x in row.get("source_st") or []}),
                "parent_ids": [str(row["memory_fact_id"])],
                "operation": "initial",
            }
        )
    entries.sort(key=lambda x: x["entry_id"])
    return entries


def content_for_prompt(entry: dict[str, Any]) -> str:
    return str(entry["memory_text"])[:2000]


def make_judge_prompt(a: dict[str, Any], b: dict[str, Any], similarity: float) -> str:
    return JUDGE_PROMPT.format(
        similarity=f"{similarity:.6f}",
        content_a=content_for_prompt(a),
        content_b=content_for_prompt(b),
    )


def make_merge_prompt(a: dict[str, Any], b: dict[str, Any], instruction: str) -> str:
    return MERGE_PROMPT.format(
        instruction=instruction,
        content_a=content_for_prompt(a),
        content_b=content_for_prompt(b),
    )


def strict_json(raw: str) -> dict[str, Any]:
    if not raw.strip():
        raise ResponseError("EMPTY", "empty response")
    try:
        value = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        raise ResponseError("JSON_INVALID", str(exc)) from exc
    if not isinstance(value, dict):
        raise ResponseError("SCHEMA_INVALID", "response root must be object")
    return value


class ResponseError(RuntimeError):
    def __init__(self, error_class: str, message: str):
        super().__init__(message)
        self.error_class = error_class


def validate_judge(raw: str) -> dict[str, Any]:
    value = strict_json(raw)
    expected = {"action", "target", "merge_instruction", "reason"}
    if set(value) != expected:
        raise ResponseError("SCHEMA_INVALID", f"judge keys {sorted(value)} != {sorted(expected)}")
    if value["action"] not in {"delete", "merge", "nothing"}:
        raise ResponseError("SCHEMA_INVALID", "invalid action")
    if value["target"] not in {"a", "b"}:
        raise ResponseError("SCHEMA_INVALID", "invalid target")
    if not isinstance(value["merge_instruction"], str) or not isinstance(value["reason"], str):
        raise ResponseError("SCHEMA_INVALID", "judge strings invalid")
    if value["action"] == "merge" and not value["merge_instruction"].strip():
        raise ResponseError("SCHEMA_INVALID", "merge instruction required")
    if value["action"] != "merge" and value["merge_instruction"] != "":
        raise ResponseError("SCHEMA_INVALID", "merge instruction must be empty")
    return value


def validate_merge(raw: str) -> dict[str, Any]:
    value = strict_json(raw)
    expected = {"content", "keywords"}
    if set(value) != expected:
        raise ResponseError("SCHEMA_INVALID", f"merge keys {sorted(value)} != {sorted(expected)}")
    if not isinstance(value["content"], str) or not value["content"].strip():
        raise ResponseError("SCHEMA_INVALID", "merge content required")
    if not isinstance(value["keywords"], list) or not all(isinstance(x, str) for x in value["keywords"]):
        raise ResponseError("SCHEMA_INVALID", "keywords must be strings")
    return value


def pair_key(a_id: str, b_id: str) -> tuple[str, str]:
    return tuple(sorted((a_id, b_id)))  # type: ignore[return-value]


def best_pair(
    entries: list[dict[str, Any]],
    embeddings: dict[str, list[float]],
    preserved: set[tuple[str, str]],
) -> tuple[int, int, float] | None:
    ids = [entry["entry_id"] for entry in entries]
    matrix = np.asarray([embeddings[entry_id] for entry_id in ids], dtype=np.float32)
    similarities = matrix @ matrix.T
    best: tuple[float, str, str, int, int] | None = None
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            aid, bid = entries[i]["entry_id"], entries[j]["entry_id"]
            if pair_key(aid, bid) in preserved:
                continue
            sim = float(similarities[i, j])
            lo, hi = sorted((aid, bid))
            candidate = (-sim, lo, hi, i, j)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        return None
    return best[3], best[4], -best[0]


def normalized_vectors(vectors: list[list[float]]) -> list[list[float]]:
    out = []
    for vec in vectors:
        norm = math.sqrt(sum(x * x for x in vec))
        if not norm:
            raise ValueError("zero embedding")
        out.append([x / norm for x in vec])
    return out


class Embedder:
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)

    def encode(self, texts: list[str]) -> list[list[float]]:
        arr = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [[float(x) for x in row] for row in arr]


def merge_entry(a: dict[str, Any], b: dict[str, Any], merged: dict[str, Any], iteration: int) -> dict[str, Any]:
    parent_ids = sorted(set(a["parent_ids"]) | set(b["parent_ids"]))
    content = merged["content"].strip()
    digest = sha256_text(canonical_json({"parents": parent_ids, "iteration": iteration, "content": content}))[:16]
    mention_times = sorted(
        set((a.get("time_info") or {}).get("mention_times") or [])
        | set((b.get("time_info") or {}).get("mention_times") or [])
    )
    event_times = sorted(
        {
            value
            for value in ((a.get("time_info") or {}).get("event_time"), (b.get("time_info") or {}).get("event_time"))
            if value and value != "unknown"
        }
    )
    source_st = sorted({tuple(x) for x in a.get("source_st", [])} | {tuple(x) for x in b.get("source_st", [])})
    return {
        "entry_id": f"mrmerge.{iteration:04d}.{digest}",
        "memory_text": content,
        "time_info": {
            "mention_times": mention_times,
            "event_time": event_times[0] if len(event_times) == 1 else "multiple" if event_times else "unknown",
            "event_times_lineage": event_times,
        },
        "source_session_ids": sorted(set(a.get("source_session_ids", [])) | set(b.get("source_session_ids", []))),
        "source_st": source_st,
        "parent_ids": parent_ids,
        "operation": "merge",
        "keywords": merged["keywords"],
    }


def classify_exception(exc: Exception) -> str:
    if isinstance(exc, ResponseError):
        return exc.error_class
    text = str(exc).lower()
    if "429" in text or "rate_limit" in text:
        return "RATE_LIMIT"
    return "TRANSPORT"


def call_minimax(prompt: str, model: str, max_tokens: int) -> str:
    # Disable the OpenAI SDK's hidden retries: one journal must correspond to
    # exactly one network dispatch. MR-v1 performs its only exact retry at the
    # journal state-machine level.
    client = wp.client_for(model).with_options(max_retries=0, timeout=300)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_completion_tokens=max_tokens,
        extra_body={"reasoning_split": True},
        response_format={"type": "json_object"},
    )
    return (response.choices[0].message.content or "").strip()


def attempt_identity(
    *,
    qid: str,
    stage: str,
    iteration: int,
    pair: tuple[str, str],
    prompt: str,
    attempt: int,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        "protocol_id": "memrefine-adapted-mr-v1.1",
        "question_id": qid,
        "stage": stage,
        "iteration": iteration,
        "pair_ids": list(pair),
        "attempt": attempt,
        "prompt_sha256": sha256_text(prompt),
        "fingerprint": fingerprint,
    }


def journaled_call(
    *,
    output: Path,
    qid: str,
    stage: str,
    iteration: int,
    pair: tuple[str, str],
    prompt: str,
    validator: Callable[[str], dict[str, Any]],
    fingerprint: str,
    model: str,
    max_tokens: int,
    provider: Callable[[str, str, int], str] = call_minimax,
) -> dict[str, Any]:
    attempts_dir = output / qid / "attempts"
    prompt_sha = sha256_text(prompt)
    base = f"{iteration:04d}_{stage}_{prompt_sha[:16]}"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        path = attempts_dir / f"{base}_attempt{attempt}.json"
        if path.exists():
            journal = json.loads(path.read_text())
            expected = attempt_identity(
                qid=qid,
                stage=stage,
                iteration=iteration,
                pair=pair,
                prompt=prompt,
                attempt=attempt,
                fingerprint=fingerprint,
            )
            if any(journal.get(k) != v for k, v in expected.items()):
                raise RuntimeError(f"attempt identity mismatch: {path}")
            if journal.get("status") == "VALIDATED_SUCCESS":
                value = validator(journal.get("raw", ""))
                if sha256_text(canonical_json(value)) != journal.get("parsed_sha256"):
                    raise RuntimeError(f"validated journal hash mismatch: {path}")
                return value
            if journal.get("status") == "STARTED":
                error_class = "TRANSPORT"
            else:
                error_class = journal.get("error_class")
            if error_class not in RETRYABLE or attempt == MAX_ATTEMPTS:
                raise ResponseError(str(error_class or "INTERNAL"), f"journal terminal: {path}")
            continue

        identity = attempt_identity(
            qid=qid,
            stage=stage,
            iteration=iteration,
            pair=pair,
            prompt=prompt,
            attempt=attempt,
            fingerprint=fingerprint,
        )
        started = identity | {"status": "STARTED", "started_at": time.time(), "model": model}
        atomic_json(path, started)
        raw: str | None = None
        try:
            try:
                raw = provider(prompt, model, max_tokens)
            except Exception as exc:
                error_class = classify_exception(exc)
                raise ResponseError(error_class, str(exc)) from exc
            if not raw.strip():
                raise ResponseError("EMPTY", "empty response")
            try:
                parsed = validator(raw)
            except ResponseError:
                raise
            except Exception as exc:
                raise ResponseError("INTERNAL", f"local validator failure: {exc}") from exc
            final = started | {
                "status": "VALIDATED_SUCCESS",
                "finished_at": time.time(),
                "raw": raw,
                "raw_sha256": sha256_text(raw),
                "parsed": parsed,
                "parsed_sha256": sha256_text(canonical_json(parsed)),
            }
            atomic_json(path, final)
            return parsed
        except Exception as exc:  # provider or strict response validation only
            error_class = classify_exception(exc)
            final = started | {
                "status": "ERROR",
                "finished_at": time.time(),
                "error_class": error_class,
                "error": str(exc),
            }
            if raw is not None:
                final["raw"] = raw
                final["raw_sha256"] = sha256_text(raw)
            atomic_json(path, final)
            append_jsonl(output / "errors.jsonl", final)
            if error_class not in RETRYABLE or attempt == MAX_ATTEMPTS:
                raise
    raise RuntimeError("unreachable")


@dataclass
class CompressionState:
    entries: list[dict[str, Any]]
    embeddings: dict[str, list[float]]
    preserved: set[tuple[str, str]]
    iteration: int = 0
    n_delete: int = 0
    n_merge: int = 0
    n_preserve: int = 0


def state_json(state: CompressionState, *, qid: str, initial_tokens: int, snapshots: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol_id": "memrefine-adapted-mr-v1.1",
        "question_id": qid,
        "iteration": state.iteration,
        "initial_tokens": initial_tokens,
        "current_tokens": memory_tokens(state.entries),
        "entries": state.entries,
        "embeddings": state.embeddings,
        "preserved_pairs": [list(x) for x in sorted(state.preserved)],
        "counts": {"delete": state.n_delete, "merge": state.n_merge, "preserve": state.n_preserve},
        "snapshots": snapshots,
    }


def oracle_scan_prompt(prompt: str, source_rows: list[dict[str, Any]]) -> list[str]:
    del source_rows  # kept in the signature so callers cannot accidentally scan a richer record
    hits = []
    for key in FORBIDDEN_PROMPT_KEYS:
        marker = f'"{key}"'
        if marker in prompt:
            hits.append(key)
    return sorted(hits)


def config_fingerprint(protocol: dict[str, Any], qid: str, store_path: Path, model: str) -> str:
    config = {
        "base_protocol_sha256": sha256_file(BASE_PROTOCOL),
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": script_sha256(),
        "prompt_source_sha256": prompt_source_sha256(),
        "store_sha256": sha256_file(store_path),
        "question_id": qid,
        "model": model,
        "temperature": 0,
        "max_completion_tokens": protocol["adaptation"]["max_completion_tokens"],
        "embedding_model": MODEL_NAME,
        "embedding_revision": MODEL_REVISION,
        "tokenizer": "o200k_base",
        "budgets": list(BUDGETS),
    }
    return sha256_text(canonical_json(config))


def snapshot_record(state: CompressionState, initial_tokens: int, target: float) -> dict[str, Any]:
    current = memory_tokens(state.entries)
    return {
        "target_ratio": target,
        "target_tokens": round(initial_tokens * target),
        "realized_tokens": current,
        "realized_ratio": current / initial_tokens,
        "n_entries": len(state.entries),
        "iteration": state.iteration,
        "entries": state.entries,
        "counts": {"delete": state.n_delete, "merge": state.n_merge, "preserve": state.n_preserve},
        "budget_attained": current <= round(initial_tokens * target),
    }


def compress_store(
    *,
    qid: str,
    output: Path,
    model: str,
    embedder: Any,
    provider: Callable[[str, str, int], str],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    store_path = STORE_DIR / f"{qid}.json"
    store = load_store(qid)
    fingerprint = config_fingerprint(protocol, qid, store_path, model)
    qdir = output / qid
    manifest_path = qdir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("fingerprint") != fingerprint:
            raise RuntimeError("resume fingerprint mismatch")
    else:
        manifest = {
            "protocol_id": "memrefine-adapted-mr-v1.1",
            "question_id": qid,
            "fingerprint": fingerprint,
            "model": model,
            "temperature": 0,
            "max_completion_tokens": protocol["adaptation"]["max_completion_tokens"],
            "input_store_sha256": sha256_file(store_path),
            "implementation_sha256": script_sha256(),
            "prompt_source_sha256": prompt_source_sha256(),
            "status": "STARTED",
            "api_calls": 0,
        }
        atomic_json(manifest_path, manifest)

    state_path = qdir / "state.json"
    if state_path.exists():
        saved = json.loads(state_path.read_text())
        entries = saved["entries"]
        state = CompressionState(
            entries=entries,
            embeddings={k: [float(x) for x in v] for k, v in saved["embeddings"].items()},
            preserved={tuple(x) for x in saved["preserved_pairs"]},
            iteration=int(saved["iteration"]),
            n_delete=int(saved["counts"]["delete"]),
            n_merge=int(saved["counts"]["merge"]),
            n_preserve=int(saved["counts"]["preserve"]),
        )
        initial_tokens = int(saved["initial_tokens"])
        snapshots = saved.get("snapshots") or {}
    else:
        entries = make_initial_entries(store)
        vectors = embedder.encode([x["memory_text"] for x in entries])
        if len(vectors) != len(entries):
            raise RuntimeError("embedding count mismatch")
        state = CompressionState(entries=entries, embeddings={e["entry_id"]: v for e, v in zip(entries, vectors, strict=True)}, preserved=set())
        initial_tokens = memory_tokens(entries)
        snapshots: dict[str, Any] = {}
        atomic_json(state_path, state_json(state, qid=qid, initial_tokens=initial_tokens, snapshots=snapshots))

    target50 = round(initial_tokens * 0.50)
    while memory_tokens(state.entries) > target50:
        proposal = best_pair(state.entries, state.embeddings, state.preserved)
        if proposal is None:
            break
        i, j, similarity = proposal
        a, b = state.entries[i], state.entries[j]
        state.iteration += 1
        pair = pair_key(a["entry_id"], b["entry_id"])
        judge_prompt = make_judge_prompt(a, b, similarity)
        if oracle_scan_prompt(judge_prompt, store["canonical"]):
            raise RuntimeError("oracle/prompt scan failed")
        decision = journaled_call(
            output=output,
            qid=qid,
            stage="judge",
            iteration=state.iteration,
            pair=pair,
            prompt=judge_prompt,
            validator=validate_judge,
            fingerprint=fingerprint,
            model=model,
            max_tokens=protocol["adaptation"]["max_completion_tokens"],
            provider=provider,
        )
        if decision["action"] == "nothing":
            state.preserved.add(pair)
            state.n_preserve += 1
        elif decision["action"] == "delete":
            victim = a if decision["target"] == "a" else b
            state.entries = [x for x in state.entries if x["entry_id"] != victim["entry_id"]]
            state.embeddings.pop(victim["entry_id"])
            state.preserved = {p for p in state.preserved if victim["entry_id"] not in p}
            state.n_delete += 1
        else:
            merge_prompt = make_merge_prompt(a, b, decision["merge_instruction"])
            if oracle_scan_prompt(merge_prompt, store["canonical"]):
                raise RuntimeError("oracle/prompt scan failed")
            merged = journaled_call(
                output=output,
                qid=qid,
                stage="merge",
                iteration=state.iteration,
                pair=pair,
                prompt=merge_prompt,
                validator=validate_merge,
                fingerprint=fingerprint,
                model=model,
                max_tokens=protocol["adaptation"]["max_completion_tokens"],
                provider=provider,
            )
            new_entry = merge_entry(a, b, merged, state.iteration)
            state.entries = [x for x in state.entries if x["entry_id"] not in pair] + [new_entry]
            for old in pair:
                state.embeddings.pop(old)
            state.embeddings[new_entry["entry_id"]] = embedder.encode([new_entry["memory_text"]])[0]
            state.preserved = {p for p in state.preserved if not set(pair) & set(p)}
            state.n_merge += 1
        state.entries.sort(key=lambda x: x["entry_id"])

        for ratio in BUDGETS:
            key = str(ratio)
            if key not in snapshots and memory_tokens(state.entries) <= round(initial_tokens * ratio):
                snapshots[key] = snapshot_record(state, initial_tokens, ratio)
                atomic_json(qdir / f"snapshot_{int(ratio * 100)}.json", snapshots[key])
        atomic_json(state_path, state_json(state, qid=qid, initial_tokens=initial_tokens, snapshots=snapshots))

    for ratio in BUDGETS:
        key = str(ratio)
        if key not in snapshots:
            snapshots[key] = snapshot_record(state, initial_tokens, ratio)
            atomic_json(qdir / f"snapshot_{int(ratio * 100)}.json", snapshots[key])
    calls = len(list((qdir / "attempts").glob("*.json"))) if (qdir / "attempts").exists() else 0
    status = {
        "protocol_id": "memrefine-adapted-mr-v1.1",
        "question_id": qid,
        "status": "COMPLETE" if snapshots["0.5"]["budget_attained"] else "EARLY_EXIT_BUDGET_UNATTAINED",
        "fingerprint": fingerprint,
        "initial_tokens": initial_tokens,
        "final_tokens": memory_tokens(state.entries),
        "api_calls": calls,
        "counts": {"delete": state.n_delete, "merge": state.n_merge, "preserve": state.n_preserve},
        "snapshots": {key: {k: v for k, v in value.items() if k != "entries"} for key, value in snapshots.items()},
    }
    atomic_json(qdir / "status.json", status)
    manifest.update({"status": status["status"], "api_calls": calls})
    atomic_json(manifest_path, manifest)
    return status


class FakeEmbedder:
    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            h = hashlib.sha256(text.encode()).digest()
            raw = [float(h[i] + 1) for i in range(8)]
            vectors.extend(normalized_vectors([raw]))
        return vectors


def embedding_smoke(output: Path) -> dict[str, Any]:
    import sentence_transformers

    embedder = Embedder()
    vectors = embedder.encode(["USER likes tea.", "USER likes coffee."])
    if len(vectors) != 2 or any(len(row) != 384 for row in vectors):
        raise RuntimeError("unexpected all-MiniLM-L6-v2 embedding shape")
    norms = [math.sqrt(sum(x * x for x in row)) for row in vectors]
    if any(abs(norm - 1.0) > 1e-5 for norm in norms):
        raise RuntimeError("embeddings are not normalized")
    result = {
        "status": "EMBEDDING_SMOKE_PASS",
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "sentence_transformers_version": sentence_transformers.__version__,
        "shape": [2, 384],
        "norms": norms,
        "cosine": sum(x * y for x, y in zip(vectors[0], vectors[1], strict=True)),
        "api_calls": 0,
    }
    atomic_json(output / "embedding_smoke.json", result)
    return result


def self_test() -> dict[str, Any]:
    judge_delete = '{"action":"delete","target":"b","merge_instruction":"","reason":"duplicate"}'
    judge_merge = '{"action":"merge","target":"a","merge_instruction":"preserve both facts","reason":"complementary"}'
    judge_nothing = '{"action":"nothing","target":"a","merge_instruction":"","reason":"distinct"}'
    assert validate_judge(judge_delete)["action"] == "delete"
    assert validate_judge(judge_merge)["action"] == "merge"
    assert validate_judge(judge_nothing)["action"] == "nothing"
    assert validate_merge('{"content":"USER likes tea and coffee.","keywords":["tea","coffee"]}')["content"]
    negatives = [
        "```json\n" + judge_delete + "\n```",
        '{"action":"delete","target":"b","merge_instruction":"","reason":"x","extra":1}',
        '{"action":"merge","target":"a","merge_instruction":"","reason":"x"}',
        '{"content":"","keywords":[]}',
    ]
    for raw in negatives[:3]:
        try:
            validate_judge(raw)
        except ResponseError:
            pass
        else:
            raise AssertionError(f"judge negative accepted: {raw}")
    try:
        validate_merge(negatives[3])
    except ResponseError:
        pass
    else:
        raise AssertionError("empty merge accepted")

    entries = [
        {"entry_id": "a", "memory_text": "A", "parent_ids": ["a"], "time_info": {}, "source_session_ids": [], "source_st": []},
        {"entry_id": "b", "memory_text": "B", "parent_ids": ["b"], "time_info": {}, "source_session_ids": [], "source_st": []},
        {"entry_id": "c", "memory_text": "C", "parent_ids": ["c"], "time_info": {}, "source_session_ids": [], "source_st": []},
    ]
    emb = {"a": [1.0, 0.0], "b": [1.0, 0.0], "c": [0.0, 1.0]}
    assert best_pair(entries, emb, set())[:2] == (0, 1)  # type: ignore[index]
    assert best_pair(entries, emb, {("a", "b")}) is not None
    merged = merge_entry(entries[0], entries[1], {"content": "A and B", "keywords": ["A", "B"]}, 1)
    assert merged["parent_ids"] == ["a", "b"]
    assert memory_tokens([merged]) == wp.n_tokens("A and B")
    prompt = make_judge_prompt(entries[0], entries[1], 1.0)
    assert "1.000000" in prompt and oracle_scan_prompt(prompt, [{"memory_text": "A"}, {"memory_text": "B"}]) == []
    assert prompt_source_sha256() == sha256_text(JUDGE_PROMPT + "\n---MERGE---\n" + MERGE_PROMPT)
    return {
        "status": "PASS",
        "judge_positive": 3,
        "response_negative": 4,
        "pair_tie_break": "PASS",
        "merge_lineage": "PASS",
        "oracle_prompt_scan": "PASS",
        "implementation_sha256": script_sha256(),
        "prompt_source_sha256": prompt_source_sha256(),
        "api_calls": 0,
    }


def dry_run(protocol: dict[str, Any], output: Path) -> dict[str, Any]:
    rows = []
    for qid in protocol["smoke_selection"]["question_ids"]:
        store = load_store(qid)
        entries = make_initial_entries(store)
        prompt = make_judge_prompt(entries[0], entries[1], 0.123456)
        hits = oracle_scan_prompt(prompt, store["canonical"])
        rows.append(
            {
                "question_id": qid,
                "n_entries": len(entries),
                "initial_tokens": memory_tokens(entries),
                "target_75": round(memory_tokens(entries) * 0.75),
                "target_50": round(memory_tokens(entries) * 0.50),
                "store_sha256": sha256_file(STORE_DIR / f"{qid}.json"),
                "first_prompt_sha256": sha256_text(prompt),
                "first_prompt_bytes": len(prompt.encode()),
                "oracle_hits": hits,
            }
        )
    result = {
        "protocol_id": protocol["protocol_id"],
        "status": "LOCAL_DRY_RUN_PASS" if all(not row["oracle_hits"] for row in rows) else "LOCAL_DRY_RUN_FAIL",
        "n_smoke": len(rows),
        "rows": rows,
        "embedding_dependency": MODEL_NAME,
        "embedding_revision": MODEL_REVISION,
        "implementation_sha256": script_sha256(),
        "prompt_source_sha256": prompt_source_sha256(),
        "api_calls": 0,
    }
    atomic_json(output / "dry_run.json", result)
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--embedding-smoke", action="store_true")
    p.add_argument("--enable-api", action="store_true")
    p.add_argument("--question-id")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--model", default="MiniMax-M2.7")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    protocol = load_protocol()
    if args.model != protocol["adaptation"]["compression_model"]:
        raise SystemExit(f"model must remain {protocol['adaptation']['compression_model']}")
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, indent=2))
        return 0
    if args.embedding_smoke:
        print(json.dumps(embedding_smoke(args.output_dir), ensure_ascii=False, indent=2))
        return 0
    if args.dry_run or not args.enable_api:
        result = dry_run(protocol, args.output_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "LOCAL_DRY_RUN_PASS" else 1
    if args.smoke:
        raise SystemExit("live --smoke is locked until the preregistered first-store gate passes")
    if not args.question_id:
        raise SystemExit("live API requires explicit --question-id")
    if args.question_id != protocol["smoke_selection"]["question_ids"][0]:
        raise SystemExit("first live gate is locked to the first preregistered smoke store")
    if args.output_dir == DEFAULT_OUTPUT:
        raise SystemExit("live API requires a fresh explicit --output-dir")
    status = compress_store(
        qid=args.question_id,
        output=args.output_dir,
        model=args.model,
        embedder=Embedder(),
        provider=call_minimax,
        protocol=protocol,
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if status["status"] in {"COMPLETE", "EARLY_EXIT_BUDGET_UNATTAINED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
