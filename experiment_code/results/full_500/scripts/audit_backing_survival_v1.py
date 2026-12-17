#!/usr/bin/env python3
"""Offline, post-experiment structural backing audit; never calls a model."""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import glob
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import re
import subprocess
import sys

import numpy as np
import tiktoken
from tiktoken_ext import openai_public

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "results/full_500"
OUT = ROOT / "backing_survival_v1"
IRR = {"full": 0.0, "partial": 0.5, "none": 1.0}
CONFIGS = [(mode, budget, seeds) for mode in ("safe_first", "random", "freq")
           for budget in (0.75, 0.5) for seeds in ([0, 1, 2] if mode != "freq" else [0],)]
CONFIGS += [("allstore", 1.0, [0])]


def basis_survival(basis: list[int], keep: set[int]) -> str:
    if not basis:
        return "empty_basis"
    n_alive = sum(j in keep for j in basis)
    return "all" if n_alive == len(basis) else "none" if n_alive == 0 else "partial"


def lexical_basis(texts: list[str]) -> list[list[int]]:
    words = [set(re.findall(r"[a-z0-9]+", t.lower())) for t in texts]
    return [sorted((j for j in range(len(texts)) if j != i),
                   key=lambda j: -len(words[i] & words[j]))[:8]
            for i in range(len(texts))]


def retained(qid: str, entries: list[dict], scores: dict, mode: str, budget: float, seed: int) -> set[int]:
    n = len(entries)
    count = max(1, round(n * budget))
    if mode == "allstore":
        return set(range(n))
    if mode == "freq":
        return set(sorted(range(n), key=lambda i: (-entries[i].get("mention_count_proxy", 1),
                                                  entries[i]["memory_fact_id"]))[:count])
    if mode == "safe_first":
        rng = random.Random(f"sr:{seed}:{qid}")
        full = [i for i, c in enumerate(entries) if scores[c["memory_fact_id"]] == 0]
        rest = [i for i, c in enumerate(entries) if scores[c["memory_fact_id"]] > 0]
        rng.shuffle(full)
        rng.shuffle(rest)
        return set(range(n)).difference((full + rest)[:n-count])
    if mode != "random":
        raise ValueError(f"Unsupported mode: {mode}")
    rng = random.Random(f"r:{seed}:{qid}")
    return set(sorted(range(n), key=lambda _: rng.random())[:count])


def pure_reference(qa_source: str, probe_source: str, stores: dict, scores: dict) -> dict:
    """Compile only named AST functions/constants, never module top-level imports or calls."""
    qa_tree = ast.parse(qa_source)
    selected = [n for n in qa_tree.body if isinstance(n, ast.FunctionDef)
                and n.name in {"irr_map", "keep_set", "render"}]
    assert {n.name for n in selected} == {"irr_map", "keep_set", "render"}
    env = {"stores": stores, "scores_raw": scores, "random": random}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "qa_rows_pure_ast", "exec"), env)
    probe_tree = ast.parse(probe_source)
    for n in probe_tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if n.targets[0].id in {"STORE_P", "WORLD_P", "IRR"}:
                env[n.targets[0].id] = ast.literal_eval(n.value)
    assert env["IRR"] == IRR
    assert isinstance(env["STORE_P"], str) and isinstance(env["WORLD_P"], str)
    return env


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class InputLedger:
    def __init__(self, destination: Path):
        self.raw = destination.open("wb")
        self.stream = gzip.GzipFile(filename="", mode="wb", fileobj=self.raw, mtime=0)
        self.count = 0
        self.groups = defaultdict(lambda: {"files": 0, "bytes": 0, "ordered_read_sha256": hashlib.sha256()})

    def read(self, path: Path) -> bytes:
        data = path.read_bytes()
        rel = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
        row = {"path": rel, "size_bytes": len(data), "sha256": digest(data)}
        line = (json.dumps(row, sort_keys=True) + "\n").encode()
        self.stream.write(line)
        self.count += 1
        group = str(path.parent.relative_to(REPO)) if path.is_relative_to(REPO) else str(path.parent)
        self.groups[group]["files"] += 1
        self.groups[group]["bytes"] += len(data)
        self.groups[group]["ordered_read_sha256"].update(line)
        return data

    def json(self, path: Path):
        return json.loads(self.read(path))

    def close(self) -> dict:
        self.stream.close()
        self.raw.close()
        return {k: {**v, "ordered_read_sha256": v["ordered_read_sha256"].hexdigest()}
                for k, v in sorted(self.groups.items())}


def inventory(directory: Path) -> dict:
    """Digest every directory entry's relative name and byte size; content is in the read ledger."""
    h = hashlib.sha256()
    n = size = 0
    for path in sorted(directory.iterdir()):
        if path.is_file():
            b = path.stat().st_size
            h.update((json.dumps([path.name, b], separators=(",", ":")) + "\n").encode())
            n += 1
            size += b
    return {"files": n, "bytes": size, "name_size_inventory_sha256": h.hexdigest(),
            "definition": "sorted JSON [basename,size_bytes] lines; content hashes only for files actually read"}


def distribution(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"n": 0}
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max()),
            **{f"p{q:02d}": float(np.percentile(a, q)) for q in (5, 25, 75, 95)}}


def key_for_cache(stage: str, qid: str, mid: str, prompt: str) -> str:
    return digest(json.dumps({"stage": stage, "question_id": qid, "key": mid,
                              "model": "MiniMax-M2.7", "prompt": prompt},
                             ensure_ascii=False, sort_keys=True).encode())


def empty_basis_counts() -> Counter:
    return Counter({"n": 0, "all": 0, "partial": 0, "none": 0, "empty_basis": 0,
                    "basis_slots": 0, "surviving_basis_slots": 0})


def offline_encoding(path: Path, ledger: InputLedger) -> tuple[tiktoken.Encoding, dict]:
    """Execute only the encoding constructor with a local-only rank loader; no download path."""
    data = ledger.read(path.resolve())
    source_path = Path(openai_public.__file__).resolve()
    source = ledger.read(source_path).decode()
    constructor = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "o200k_base")
    evidence = {"local_path": str(path.resolve()), "sha256": digest(data),
                "source_url": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
                "package_constructor_sha256": digest(ast.dump(constructor).encode())}
    def local_ranks(url: str, expected_hash: str) -> dict:
        assert url == evidence["source_url"]
        assert digest(data) == expected_hash, "Tokenizer SHA256 does not match installed tiktoken constructor"
        evidence["matches_tiktoken_expected_hash"] = True
        return {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in data.splitlines() if line)}
    env = {"load_tiktoken_bpe": local_ranks}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant):
                env[node.targets[0].id] = ast.literal_eval(node.value)
    exec(compile(ast.Module(body=[constructor], type_ignores=[]), "offline_o200k_constructor", "exec"), env)
    return tiktoken.Encoding(**env["o200k_base"]()), evidence


def main(encoding_file: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    validation = self_test()
    ledger = InputLedger(OUT / "input_hashes.jsonl.gz")
    qa_source = ledger.read(ROOT / "scripts/qa_rows.py").decode()
    probe_source = ledger.read(ROOT / "scripts/probe_500_b2.py").decode()
    ledger.read(REPO / "experiments/run_high_low_split.py")
    ledger.read(REPO / "experiments/wp_common.py")
    ledger.read(ROOT / "scripts/build_500_stores.py")
    ledger.read(ROOT / "scripts/qa_ss.py")
    ledger.read(ROOT / "scripts/build_session_summary.py")
    ledger.read(REPO / "paper_a/REVISION_PLAN_2026-09-08.md")
    ledger.read(Path(__file__).resolve())
    scores = ledger.json(ROOT / "probe_b2/scores_b2.json")
    errors_ds = ledger.json(ROOT / "probe_b2/errors_ds.json")
    errors_m27 = ledger.json(ROOT / "probe_b2/errors_m27.json")
    prior_summary = ledger.json(ROOT / "probe_b2/PROBE_SUMMARY.json")
    fallback_items = {(r["qid"], r["mid"]) for r in errors_ds}
    assert len(fallback_items) == 4 == prior_summary["ds_fallback_items"]
    assert not errors_m27
    stores, recorded_tokens = {}, {}
    for path in sorted((ROOT / "stores").glob("*.json")):
        raw = ledger.json(path)
        qid = raw["question_id"]
        assert qid not in stores
        assert raw["n_canonical"] == len(raw["canonical"])
        # Strict projection: no answer, question, type, group, evidence or source-session fields
        # enter any selection, lexical basis, prompt replay, or context rendering.
        stores[qid] = {"canonical": [{k: c[k] for k in
                       ("memory_fact_id", "memory_text", "time_info", "mention_count_proxy")}
                       for c in raw["canonical"]]}
        recorded_tokens[qid] = raw["store_tokens"]
        assert set(scores[qid]) == {c["memory_fact_id"] for c in stores[qid]["canonical"]}
        assert all(v in IRR.values() for v in scores[qid].values())
    assert len(stores) == 500 and set(scores) == set(stores)
    env = pure_reference(qa_source, probe_source, stores, scores)
    raw_qa = [json.loads(line) for line in ledger.read(ROOT / "qa_rows/qa_predictions.jsonl").decode().splitlines() if line]
    qa = {}
    abstention = {}
    duplicate_qa = []
    for row in raw_qa:
        qid = row["question_id"]
        if qid in abstention:
            assert abstention[qid] == row["is_abstention"]
        abstention[qid] = row["is_abstention"]
        key = (qid, row["mode"], row["budget"], row["seed"])
        if key in qa:
            assert (qa[key]["n_keep"], qa[key]["n_canon"]) == (row["n_keep"], row["n_canon"])
            duplicate_qa.append({"question_id": qid, "mode": row["mode"], "budget": row["budget"],
                                 "seed": row["seed"], "n_keep_n_canon_equal": True})
            continue  # Frozen analysis uses keep-first; all duplicate retained counts are verified.
        qa[key] = row
    assert set(abstention) == set(stores)
    assert sum(not a for a in abstention.values()) == 470
    inventories_before = {str(p.relative_to(REPO)): inventory(p) for p in
                          [ROOT / "stores", ROOT / "stores_ss", ROOT / "probe_b2/llm_cache", ROOT / "probe_b2/ds_cache"]}
    original_glob = glob.glob(str(ROOT / "probe_b2/llm_cache/*.json"))
    cache_order = {Path(p).name: i for i, p in enumerate(original_glob)}
    sidecars = {}
    for path in sorted((ROOT / "probe_b2/llm_cache").glob("*.invalid*.json")):
        d = ledger.json(path)
        h = d["prompt_sha256"]
        assert path.name.startswith(h + ".invalid")
        sidecars.setdefault(h, []).append({"path": path, "payload": d, "glob_position": cache_order[path.name]})
    sidecar_items = {(x["payload"]["question_id"], x["payload"]["key"].removesuffix(":w"))
                     for values in sidecars.values() for x in values}
    assert len(sidecar_items) == 18
    exclusions = ledger.json(OUT / "cache_lineage_exclusions.json")
    assert set(exclusions["question_ids"]) == {q for q, _ in sidecar_items}
    assert {(x["question_id"], x["memory_fact_id"]) for x in exclusions["items"]} == sidecar_items
    enc, encoder_evidence = offline_encoding(encoding_file, ledger)
    aggregates = {}
    token_values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    verdicts = Counter()
    ds_transitions = Counter()
    cache_counts = Counter()
    token_mismatches = []
    examples = {}
    replay_count = qa_count = 0
    missing_qa = []
    score_checked = 0
    total_basis_slots = 0
    allstore_counts = {}
    sidecar_lineage = []
    run_path = OUT / "per_qid_seed.jsonl"
    run_stream = run_path.open("w")
    for qi, (qid, store) in enumerate(sorted(stores.items()), 1):
        cs = store["canonical"]
        texts = [c["memory_text"] for c in cs]
        basis = lexical_basis(texts)
        total_basis_slots += sum(map(len, basis))
        final = []
        for i, c in enumerate(cs):
            mid = c["memory_fact_id"]
            prompts = {
                "store": env["STORE_P"].format(t=texts[i], b="\n".join(f"- {texts[j]}" for j in basis[i])),
                "world": env["WORLD_P"].format(t=texts[i]),
            }
            first = {}
            first_valid = {}
            item_sidecars = []
            for channel in ("store", "world"):
                stage = "pb_" + channel
                cache_mid = mid if channel == "store" else mid + ":w"
                h = key_for_cache(stage, qid, cache_mid, prompts[channel])
                p = ROOT / "probe_b2/llm_cache" / (h + ".json")
                d = ledger.json(p)  # Missing/invalid cache is fatal, never implicitly "none".
                assert (d["stage"], d["question_id"], d["key"], d["prompt_sha256"]) == (stage, qid, cache_mid, h)
                v = str(d["json"]["recoverable"]).lower()
                assert v in IRR, (p, v)
                first[channel] = v
                first_valid[channel] = v
                for sidecar in sorted(sidecars.get(h, []), key=lambda x: x["glob_position"]):
                    sd = sidecar["payload"]
                    assert (sd["stage"], sd["question_id"], sd["key"]) == (stage, qid, cache_mid)
                    shadowed = sidecar["glob_position"] > cache_order[p.name]
                    item_sidecars.append({"channel": channel, "path": str(sidecar["path"].relative_to(REPO)),
                          "valid_cache_verdict": v, "invalid_after_valid_in_current_glob": shadowed,
                          "valid_cache_glob_position": cache_order[p.name], "invalid_glob_position": sidecar["glob_position"],
                          "current_glob_execution_default": "none" if shadowed else None})
                    if shadowed:
                        # Explicit replay of the frozen runner's bug, NOT a semantic verdict.
                        # Every item with any invalid sidecar is excluded from channel statistics.
                        assert not sd.get("json")
                        first[channel] = "none"
                        cache_counts["invalid_sidecar_shadowed_channels"] += 1
                cache_counts["m27_final_channels"] += 1
            result = dict(first)
            if "partial" in first.values():
                cache_counts["partial_band_items"] += 1
                h = digest((qid + mid).encode())[:40]
                for channel in ("store", "world"):
                    if first[channel] != "partial":
                        continue
                    cache_counts["ds_requested_channels"] += 1
                    p = ROOT / "probe_b2/ds_cache" / f"{channel[0]}_{h}.json"
                    if (qid, mid) in fallback_items:
                        # Original one_ds returns out=None on *any* item error. Its score loop
                        # then retains both first-pass channels, even if another DS cache exists.
                        cache_counts["ds_fallback_channels"] += 1
                        if p.exists():
                            ignored = ledger.json(p)
                            assert ignored["v"] in IRR
                            cache_counts["ds_cached_channels_ignored_by_item_fallback"] += 1
                        continue
                    d = ledger.json(p)
                    v = str(d["v"]).lower()
                    assert v in IRR, (p, v)
                    result[channel] = v
                    ds_transitions[f"{channel}:partial->{v}"] += 1
                    cache_counts["ds_applied_channels"] += 1
            assert min(IRR[result["store"]], IRR[result["world"]]) == scores[qid][mid], (qid, mid, first, result)
            score_checked += 1
            if (qid, mid) in sidecar_items:
                strict = dict(first_valid)
                missing_strict = []
                for channel in ("store", "world"):
                    if strict[channel] != "partial" or (qid, mid) in fallback_items:
                        continue
                    p = ROOT / "probe_b2/ds_cache" / f"{channel[0]}_{digest((qid + mid).encode())[:40]}.json"
                    if p.exists():
                        d = ledger.json(p)
                        assert d["v"] in IRR
                        strict[channel] = d["v"]
                    else:
                        missing_strict.append(str(p.relative_to(REPO)))
                        strict[channel] = None
                strict_score = None if missing_strict else min(IRR[strict["store"]], IRR[strict["world"]])
                sidecar_lineage.append({"question_id": qid, "memory_fact_id": mid, "sidecars": item_sidecars,
                       "valid_first_pass_channels": first_valid, "valid_cache_final_channels": strict,
                       "missing_valid_lineage_ds_paths": missing_strict, "valid_cache_score": strict_score,
                       "frozen_score": scores[qid][mid], "in_frozen_safe_pool": scores[qid][mid] == 0,
                       "strict_score_status": "unverifiable_missing_ds" if missing_strict else "matches" if strict_score == scores[qid][mid] else "mismatch",
                       "current_glob_execution_channels": result, "current_glob_score_matches_frozen": True,
                       "excluded_from_channel_statistics": True})
                final.append(None)
            else:
                verdicts[f"store={result['store']},world={result['world']}"] += 1
                final.append(result)
        safe = {i for i, c in enumerate(cs) if scores[qid][c["memory_fact_id"]] == 0}
        safe_edges = [(i, j) for i in safe for j in basis[i] if j in safe]
        reciprocal_pairs = [(i, j) for i, j in safe_edges if i < j and i in basis[j]]
        full_text_only = sum(len(enc.encode(t, disallowed_special=())) for t in texts)
        if full_text_only != recorded_tokens[qid]:
            token_mismatches.append({"question_id": qid, "recorded_store_tokens": recorded_tokens[qid],
                                     "recomputed_text_only": full_text_only})
        text_only = [len(enc.encode(t, disallowed_special=())) for t in texts]
        full_rendered = len(enc.encode(env["render"](qid, set(range(len(cs)))), disallowed_special=()))
        allstore_counts[qid] = {"rendered": full_rendered, "text_only": full_text_only}
        for mode, budget, seeds in CONFIGS:
            name = f"{mode}@{budget}"
            if name not in aggregates:
                aggregates[name] = {"mode": mode, "budget": budget, "seeds": seeds,
                    "runs": 0, "deleted_entries": 0, "initial_safe_pool_instances": 0, "safe_pool_deleted": 0,
                    "runs_nonempty_safe_pool": 0, "runs_entire_safe_pool_deleted": 0,
                    "safe_basis_directed_edges": 0, "safe_basis_directed_edges_both_deleted": 0,
                    "safe_basis_reciprocal_pairs": 0, "safe_basis_reciprocal_pairs_both_deleted": 0,
                    "deleted_items_excluded_invalid_sidecar_lineage": 0,
                    "deleted_store_only_basis": empty_basis_counts(),
                    "deleted_store_full_world_full_basis": empty_basis_counts(), "seed_breakdown": {}}
            agg = aggregates[name]
            for seed in seeds:
                keep = retained(qid, cs, scores[qid], mode, budget, seed)
                assert keep == env["keep_set"](qid, mode, budget, seed)
                replay_count += 1
                qa_key = (qid, mode, budget, seed)
                if qa_key in qa:
                    row = qa[qa_key]
                    assert row["n_keep"] == len(keep) and row["n_canon"] == len(cs)
                    qa_count += 1
                else:
                    missing_qa.append({"question_id": qid, "mode": mode, "budget": budget, "seed": seed})
                dead = set(range(len(cs))).difference(keep)
                counts = {"deleted_store_only_basis": empty_basis_counts(),
                          "deleted_store_full_world_full_basis": empty_basis_counts()}
                for i in sorted(dead):
                    if final[i] is None:
                        continue
                    if final[i]["store"] != "full":
                        continue
                    group = "deleted_store_full_world_full_basis" if final[i]["world"] == "full" else "deleted_store_only_basis"
                    category = basis_survival(basis[i], keep)
                    count = counts[group]
                    count["n"] += 1
                    count[category] += 1
                    count["basis_slots"] += len(basis[i])
                    count["surviving_basis_slots"] += sum(j in keep for j in basis[i])
                    exkey = f"{mode}@{budget}:{group}:{category}"
                    if mode == "safe_first" and group == "deleted_store_only_basis" and exkey not in examples:
                        # Fixed lexicographic qid/item and ascending seed selection; no semantic curation.
                        examples[exkey] = {"question_id": qid, "mode": mode, "budget": budget, "seed": seed,
                            "memory_fact_id": cs[i]["memory_fact_id"], "final_channels": final[i],
                            "basis_memory_fact_ids": [cs[j]["memory_fact_id"] for j in basis[i]],
                            "retained_basis_memory_fact_ids": [cs[j]["memory_fact_id"] for j in basis[i] if j in keep],
                            "category": category, "selection": "first lexicographic qid, ascending seed, canonical item order"}
                for group, count in counts.items():
                    assert count["n"] == sum(count[c] for c in ("all", "partial", "none", "empty_basis"))
                    agg[group].update(count)
                rendered = len(enc.encode(env["render"](qid, keep), disallowed_special=()))
                text = sum(text_only[i] for i in keep)
                measurements = {"rendered_tokens": rendered, "text_only_tokens": text,
                                "rendered_ratio_to_allstore": rendered / full_rendered,
                                "text_only_ratio_to_allstore": text / full_text_only}
                for population in ["all_500"] + (["answerable_470"] if not abstention[qid] else []):
                    for metric, value in measurements.items():
                        token_values[name][population][metric].append(value)
                run = {"question_id": qid, "mode": mode, "budget": budget, "seed": seed, "n_canonical": len(cs),
                       "n_keep": len(keep), "n_deleted": len(dead), "initial_safe_pool": len(safe),
                       "safe_pool_deleted": len(safe & dead), "nonempty_safe_pool": bool(safe),
                       "deleted_items_excluded_invalid_sidecar_lineage": sum(final[i] is None for i in dead),
                       "entire_safe_pool_deleted": bool(safe) and safe <= dead,
                       "safe_basis_directed_edges": len(safe_edges),
                       "safe_basis_directed_edges_both_deleted": sum(i in dead and j in dead for i, j in safe_edges),
                       "safe_basis_reciprocal_pairs": len(reciprocal_pairs),
                       "safe_basis_reciprocal_pairs_both_deleted": sum(i in dead and j in dead for i, j in reciprocal_pairs),
                       **counts, **measurements, "qa_prediction_present": qa_key in qa,
                       "retained_ids_sha256": digest("\n".join(cs[i]["memory_fact_id"] for i in sorted(keep)).encode())}
                run_stream.write(json.dumps(run, sort_keys=True) + "\n")
                agg["runs"] += 1
                agg["deleted_entries"] += len(dead)
                agg["initial_safe_pool_instances"] += len(safe)
                agg["safe_pool_deleted"] += len(safe & dead)
                agg["deleted_items_excluded_invalid_sidecar_lineage"] += run["deleted_items_excluded_invalid_sidecar_lineage"]
                agg["runs_nonempty_safe_pool"] += bool(safe)
                agg["runs_entire_safe_pool_deleted"] += bool(safe) and safe <= dead
                for field in ("safe_basis_directed_edges", "safe_basis_directed_edges_both_deleted",
                              "safe_basis_reciprocal_pairs", "safe_basis_reciprocal_pairs_both_deleted"):
                    agg[field] += run[field]
                sd = agg["seed_breakdown"].setdefault(str(seed), {"runs": 0, "qa_rows_present": 0,
                                      "deleted_store_only_basis": empty_basis_counts(),
                                      "deleted_store_full_world_full_basis": empty_basis_counts()})
                sd["runs"] += 1
                sd["qa_rows_present"] += qa_key in qa
                for group, count in counts.items():
                    sd[group].update(count)
        if qi % 25 == 0:
            print(f"audited {qi}/500 stores; {score_checked} score replays; {replay_count} retained sets", flush=True)
    run_stream.close()
    summary_token_mismatches = []
    summary_token_rows = []
    summary_qids = set()
    for path in sorted((ROOT / "stores_ss").glob("*.json")):
        store = ledger.json(path)
        qid = store["question_id"]
        assert qid in stores and qid not in summary_qids
        summary_qids.add(qid)
        cs = store["canonical"]
        assert store["n_canonical"] == len(cs)
        context = "\n".join(f"- [{(c['time_info'].get('mention_times') or ['?'])[0]}] {c['memory_text']}" for c in cs)
        rendered = len(enc.encode(context, disallowed_special=()))
        text_only_count = sum(len(enc.encode(c["memory_text"], disallowed_special=())) for c in cs)
        if store["store_tokens"] != text_only_count:
            summary_token_mismatches.append({"question_id": qid, "recorded_store_tokens": store["store_tokens"],
                                             "recomputed_text_only": text_only_count})
        measurements = {"rendered_tokens": rendered, "text_only_tokens": text_only_count,
                        "rendered_ratio_to_allstore": rendered / allstore_counts[qid]["rendered"],
                        "text_only_ratio_to_allstore": text_only_count / allstore_counts[qid]["text_only"]}
        for population in ["all_500"] + (["answerable_470"] if not abstention[qid] else []):
            for metric, value in measurements.items():
                token_values["session_summary@1.0"][population][metric].append(value)
        summary_token_rows.append({"question_id": qid, "mode": "session_summary", "budget": 1.0,
                                   "n_canonical": len(cs), **measurements})
    assert summary_qids == set(stores)
    summary_token_path = OUT / "session_summary_tokens.jsonl"
    summary_token_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in summary_token_rows))
    validation.update({"all_frozen_scores_reconstructed": score_checked,
                       "frozen_score_reconstruction_scope": "Current glob order, explicitly replaying invalid-sidecar defaults for 12 channels. Matches the saved scores; does not establish historical execution order or validate invalid channels.",
                       "valid_channel_items_without_sidecars": sum(verdicts.values()),
                       "original_ast_retention_replays": replay_count,
                       "canonical_prediction_retained_counts_matched": qa_count,
                       "oracle_selection_input_projection": "pass",
                       "exact_prompt_hash_and_cache_metadata_replay": cache_counts["m27_final_channels"]})
    assert score_checked == prior_summary["n_items"] == 113478
    assert replay_count == 7500
    assert sum(verdicts.values()) + len(sidecar_lineage) == score_checked
    inventories_after = {path: inventory(REPO / path) for path in inventories_before}
    assert inventories_after == inventories_before, "Source directory changed during audit"
    validation["input_directory_inventories_unchanged"] = "pass"
    ledger_groups = ledger.close()
    token_stats = {name: {population: {metric: distribution(values) for metric, values in metrics.items()}
                          for population, metrics in populations.items()} for name, populations in token_values.items()}
    result = {"analysis_version": "backing_survival_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "kind": "post-experiment structural diagnostic; no semantic recovery or downstream-causality claim",
              "coverage": {"stores": 500, "answerable_stores_retrospective_only": 470, "items": score_checked,
                           "basis_slots": total_basis_slots, "replayed_qid_seed_runs": replay_count,
                           "qa_prediction_rows_matched": qa_count, "missing_qa_prediction_rows": missing_qa,
                           "duplicate_qa_rows": duplicate_qa, "qa_duplicate_rule": "keep-first, matching frozen statistics; all duplicate n_keep/n_canon values verified equal",
                           "items_excluded_from_channel_statistics_for_invalid_sidecars": len(sidecar_lineage),
                           "verified_channel_items": sum(verdicts.values()),
                           "unverifiable_channel_items": sum(x["strict_score_status"] == "unverifiable_missing_ds" for x in sidecar_lineage),
                           "historical_invalid_sidecar_files": sum(map(len, sidecars.values())), "new_analysis_errors": 0},
              "verdict_lineage": {"final_channel_combinations": dict(sorted(verdicts.items())),
                   "cache_coverage": dict(cache_counts), "ds_transitions": dict(sorted(ds_transitions.items())),
                   "fallback_items": [{"question_id": q, "memory_fact_id": m} for q, m in sorted(fallback_items)],
                   "fallback_rule": "Whole-item M2.7 verdict retained, exactly as final.get((q,mid)) or m27[(q,mid)] in frozen runner; four documented deterministic provider refusals. No default none is introduced.",
                   "m27_errors_recorded": len(errors_m27), "ds_item_errors_recorded": len(errors_ds)},
              "structural_by_config": aggregates,
              "structural_definitions": {
                  "basis": "Original lexical top eight other entries, ranked by shared lowercase [a-z0-9]+ tokens, stable canonical ordering for ties; exact prompt hashes checked.",
                  "store_only": "Final store=full and final world in {partial,none}; frozen initial-store labels.",
                  "all_partial_none": "All/some/zero originally supplied basis entries retained. These are lexical neighbor survival states, not semantic witness states.",
                  "pooling": "Entry incidences pooled across all 500 stores and all prescribed seeds; freq/allstore have one deterministic seed. No confidence intervals or independent-entry significance tests.",
                  "safe_basis_edges": "Directed target-to-original-basis links with both endpoints in initial r=0 pool; reciprocal pairs count undirected links whose original top-eight inclusion is mutual. Links are not entailment dependencies.",
                  "safe_pool": "All entries with frozen min(channel irrecoverability)=0, including store-full and/or world-full.",
                  "interpretation": "A surviving lexical neighbor is not sufficient for recovery; losing all original basis entries does not prove no alternate or world recovery. No post-deletion semantic probe was run."
              },
              "token_accounting": token_stats,
              "token_accounting_definition": {
                  "encoding": "tiktoken o200k_base", "tiktoken_version": importlib.metadata.version("tiktoken"),
                  "encoder_file": encoder_evidence,
                  "rendered_tokens": "Exact original QA render: newline-joined '- [first mention timestamp or ?] memory_text', including bullets/timestamps/newlines; excludes QA system/template/question and completion tokens.",
                  "text_only_tokens": "Sum of separately encoded memory_text strings, matching build_500_stores.py store_tokens definition; no timestamps, bullets or separators.",
                  "ratio": "Per-qid-seed retained token count divided by same-qid allstore count; distribution of ratios, not ratio of medians.",
                  "distribution_unit": "qid-seed context, all prescribed seeds; all_500 and answerable_470 are separately reported. Entry budgets are not token budgets.",
                  "provider_cost": "Accounting proxy only, not DeepSeek's provider tokenizer or billable token/currency cost.",
                  "stored_text_only_tokens_mismatches": token_mismatches,
                  "session_summary_stored_tokens_mismatches": summary_token_mismatches,
                  "session_summary_coverage": "500 stored contexts / 470 answerable contexts, independent of the 469 valid answerable QA outcomes; ratios compare different representations against the canonical allstore.",
                  "legacy_context_sizes": "Existing ~2.3K/~3.5K figures must be compared only after checking their tokenizer and whether timestamps/rendering were included; this audit supplies exact reproducible o200k_base rendered values."
              },
              "validation": validation,
              "provenance": {"repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                  "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
                  "script_sha256": digest(Path(__file__).read_bytes()), "input_directories": inventories_before,
                  "actual_read_groups": ledger_groups, "actual_read_file_records": ledger.count,
                  "actual_read_hash_ledger": "input_hashes.jsonl.gz",
                  "actual_read_hash_ledger_sha256": digest((OUT / "input_hashes.jsonl.gz").read_bytes()),
                  "m27_glob_filename_order_sha256": digest("\n".join(Path(p).name for p in original_glob).encode()),
                  "per_qid_seed_sha256": digest(run_path.read_bytes())}}
    result["provenance"]["session_summary_tokens_sha256"] = digest(summary_token_path.read_bytes())
    result["verdict_lineage"]["invalid_sidecar_items"] = sidecar_lineage
    result["verdict_lineage"]["invalid_sidecar_summary"] = {
        "items": len(sidecar_lineage), "shadowed_channels": cache_counts["invalid_sidecar_shadowed_channels"],
        "strict_score_status": dict(Counter(x["strict_score_status"] for x in sidecar_lineage)),
        "frozen_safe_pool_items": sum(x["in_frozen_safe_pool"] for x in sidecar_lineage),
        "question_ids": sorted({x["question_id"] for x in sidecar_lineage}),
        "rule": "Frozen runner scans *.json including invalid sidecars, whose absent JSON becomes none and can override a valid cache in filesystem order. All 18 sidecar-associated items are conservatively excluded from channel statistics. Replaying the current glob order matches the saved scores, but does not prove the historical execution order. Default values from invalid sidecars are never endorsed as semantic judgments. Scores and selections are unchanged."
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (OUT / "structural_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n")
    (OUT / "RESULTS.md").write_text(render_report(result))
    error_path = OUT / "audit_error.json"
    if error_path.exists():
        error_path.unlink()
    print(json.dumps({"validation": validation, "cache": dict(cache_counts), "missing_qa": len(missing_qa),
                      "output": str(OUT)}, indent=2))


def render_report(r: dict) -> str:
    lines = ["# Frozen initial-basis survival audit v1", "", "Post-experiment structural diagnostic; zero model calls.", "",
        "The audit checks 113,478 frozen B2 scores against exact original prompt-addressed M2.7 caches and partial-band DS caches. Four documented provider-refused items retain both first-pass M2.7 channels under the frozen whole-item fallback. A separate invalid-sidecar lineage problem affects 18 items; these are conservatively excluded from the channel-based structural denominator, leaving 113,460 items. No missing or invalid channel is accepted as a semantic `none` verdict.", "",
        "Every retained set agrees with the original pure `keep_set` function, extracted by AST without importing or executing either runner. Selection receives only item id, memory text, timestamp, mention proxy, frozen score, budget and seed. QA metadata is read only after selection for retrospective coverage and token reporting.", "",
        "## Interpretation boundary", "",
        "The supplied basis is the original lexical top eight (shared lowercase alphanumeric tokens; stable canonical tie order). `all / partial / none` counts how many of these supplied neighbors remain. A surviving neighbor is not a sufficient entailment witness; no surviving original neighbor does not prove that no alternate recovery exists. No semantic post-deletion probe or causal error attribution is performed.", "",
        "The fixed mutual-backing fixture contains two copies of one abstract fact plus two unrelated facts. Each copy is recoverable while the other remains; deleting both at a 50% entry budget removes that fact. This establishes a logical limit of independent initial-store labels, without changing the evaluated policy or estimating semantic failure incidence.", "",
        "## Invalid-sidecar lineage finding", "",
        "The frozen DS-stage loader scans `*.json`, including 18 `.invalid1.json` sidecars with no parsed JSON. Its default `none` can overwrite the corresponding valid cache depending on directory iteration order. Of the 18 affected items, strict valid-cache reconstruction disagrees with six saved scores, requires four absent DS responses, and agrees for eight items. The current glob order places 12 sidecars after their valid caches and reproduces all saved scores; this is a mechanism consistent with the artifacts, not proof of the historical execution order.", "",
        "All 18 items across 17 question IDs are excluded from channel classification regardless of current ordering or QA outcomes. Two have frozen score zero and remain part of the evaluated safe pool (`gpt4_483dd43c.c067`, `gpt4_70e84552_abs.c078`); both agree with strict valid-cache reconstruction. Frozen scores, contexts and policy behavior are unchanged. The exclusion question set and source hashes were frozen in `cache_lineage_exclusions.json` before the downstream sensitivity analysis. Each sidecar, valid verdict, current-order behavior, strict score status and frozen safe-pool membership is listed in `summary.json`.", "",
        "## Deleted store-full / world-not-full items", "",
        "Counts pool item incidences across all 500 stores and the prescribed seeds. `store-only` means final store=`full`, world=`partial` or `none`. Deterministic frequency has one seed; safe-first/random have three. These counts are descriptive and are not independent observations for significance tests.", "",
        "| Policy | Budget | Runs | Deleted store-only | All basis retained | Some retained | None retained |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, a in r["structural_by_config"].items():
        if a["mode"] == "allstore":
            continue
        c = a["deleted_store_only_basis"]
        lines.append(f"| {a['mode']} | {a['budget']:.0%} | {a['runs']} | {c['n']:,} | {c['all']:,} | {c['partial']:,} | {c['none']:,} ({c['none']/max(1,c['n']):.2%}) |")
    lines += ["", "`summary.json` separately reports deleted store-full/world-full items, all safe-pool deletions, entire-pool exhaustion, directed safe-pool basis edges, mutually included safe-pool pairs, and their joint deletions. These lexical links are not claimed to be entailment dependencies. `per_qid_seed.jsonl` provides every question/seed and token count, including reconstructed contexts whose original QA prediction is absent.", "", "## Exact token accounting", "",
        "Tokenizer: `tiktoken o200k_base`, loaded offline from the official static file and verified against the installed package's expected SHA256. Rendered counts encode the original QA context including bullets, first mention timestamps and newlines, excluding the QA template/question and completion. Text-only counts sum individually encoded memory texts, matching the store-construction definition. Values below pool all 500 stores and prescribed seeds (1,500 contexts per seeded policy/budget; 500 for deterministic policies); seeds are not averaged before these descriptive quantiles. Ratios are medians of per-question/seed ratios to the corresponding all-store context, not ratios of medians. These are entry-count budgets; the tokenizer is an accounting proxy rather than a provider bill.", "",
        "| Policy | Budget | Rendered median [P05, P95] | Text-only median | Rendered ratio median [P05, P95] |", "|---|---:|---:|---:|---:|"]
    for name, populations in r["token_accounting"].items():
        a = r["structural_by_config"].get(name, {"mode": "session_summary", "budget": 1.0})
        t = populations["all_500"]
        v, z = t["rendered_tokens"], t["rendered_ratio_to_allstore"]
        lines.append(f"| {a['mode']} | {a['budget']:.0%} | {v['median']:,.0f} [{v['p05']:,.0f}, {v['p95']:,.0f}] | {t['text_only_tokens']['median']:,.0f} | {z['median']:.3f} [{z['p05']:.3f}, {z['p95']:.3f}] |")
    lines += ["", f"Text-only accounting differs from the stored `store_tokens` field for {len(r['token_accounting_definition']['stored_text_only_tokens_mismatches'])} stores; all differences are listed in `summary.json`. Answerable-only distributions are separately available there. The old approximate 2.3K/3.5K context labels should not be treated as this exact rendered accounting without verifying their original definition.", "", "## Coverage and reproducibility", "",
        f"- {r['coverage']['stores']} stores; {r['coverage']['items']:,} item scores; {r['coverage']['replayed_qid_seed_runs']:,} retained-set replays; {r['coverage']['qa_prediction_rows_matched']:,} existing QA n_keep/n_canon matches.",
        f"- Missing original QA predictions for audited configurations: {len(r['coverage']['missing_qa_prediction_rows'])}; listed in `summary.json`. Their reconstructed contexts enter structural/token analyses only, never imputed accuracy.",
        f"- Cache coverage: `{json.dumps(r['verdict_lineage']['cache_coverage'], sort_keys=True)}`.",
        "- All input directory name/size inventories were unchanged across the run. `input_hashes.jsonl.gz` records SHA256 for every file actually read; summary records the ledger hash, per-directory read hash, original-source hashes, environment and source commit.",
        "- `structural_examples.json` contains the first fixed lexicographic examples for each safe-first store-only survival category, with IDs and basis IDs only. They are not manually selected semantic cases.",
        "- Validation includes the mutual-backing counterexample, empty/all/some/none basis categories, stable lexical ordering, exact cache prompt hashes, explicit current-glob score replay, and all canonical retained-set replays. The normal-channel coverage and invalid-sidecar exclusions are reported separately.", "",
        "```bash", ".venv/bin/python results/full_500/scripts/audit_backing_survival_v1.py --self-test", ".venv/bin/python results/full_500/scripts/audit_backing_survival_v1.py", "```", ""]
    return "\n".join(lines)


def self_test() -> dict:
    # Detects accidental all/partial/none inversion and treating an empty basis as full.
    assert basis_survival([1, 2], {1, 2}) == "all"
    assert basis_survival([1, 2], {1}) == "partial"
    assert basis_survival([1, 2], set()) == "none"
    assert basis_survival([], set()) == "empty_basis"
    # All lexical ties must retain canonical ordering, exclude the target, and cap at eight.
    assert lexical_basis(["same"] * 10)[3] == [0, 1, 2, 4, 5, 6, 7, 8]
    # A and B encode the same abstract fact. Each can be recovered if the other remains;
    # after their joint deletion, neither copy remains. This is a logical fixture, not LLM evidence.
    meanings = [{"fact-x"}, {"fact-x"}, {"unrelated-y"}, {"unrelated-z"}]
    basis = [[1], [0]]
    for target in (0, 1):
        assert meanings[target] <= set().union(*(meanings[j] for j in basis[target]))
    jointly_retained = {2, 3}
    toy_entries = [{"memory_fact_id": f"toy.{i}", "mention_count_proxy": 1} for i in range(4)]
    toy_scores = {f"toy.{i}": (0.0 if i < 2 else 1.0) for i in range(4)}
    for seed in (0, 1, 2):
        assert retained("toy", toy_entries, toy_scores, "safe_first", 0.5, seed) == jointly_retained
    assert not meanings[0] <= set().union(*(meanings[j] for j in jointly_retained))
    assert all(basis_survival(basis[i], jointly_retained) == "none" for i in (0, 1))
    return {"basis_categories": "pass", "stable_lexical_tie_order": "pass", "mutual_backing_counterexample": "pass"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--encoding-file", type=Path, default=OUT / "o200k_base.tiktoken",
                        help="Existing local official o200k_base file; SHA256 is verified; downloads are never attempted")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    else:
        try:
            main(args.encoding_file)
        except Exception as exc:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "audit_error.json").write_text(json.dumps({"error_type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n")
            raise
