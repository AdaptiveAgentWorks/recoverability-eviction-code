"""P0：对全量 haystack query-agnostic 抽取 + 两级 consolidation → 每题 canonical memory store。

复用 run_high_low_split.py 的抽取机器（import，不改原文件）：唯一改动是遍历全部
prepared["windows"] 而非只 answer-session 窗口（split 的 extract_candidates L957-959 过滤）。
consolidation 做两级 batch（全量候选单次调用会截断——计划点名的风险点）。
mention-count proxy = 每条 canonical 的 distinct source session 数（免费的方法侧频率信号，
与 split 的 targeted counting 不同源，方法运行时不碰 split 标签，天然合规）。

支持 --resume（配合火山方舟/MiniMax 配额；llm_cache 使重跑近零成本）。异常显式记录。

用法：
  uv run python experiments/run_full_extraction.py --limit 2   # smoke
  uv run python experiments/run_full_extraction.py --pilot --resume   # 99 题 pilot（seed=42 子集）
"""
from __future__ import annotations
import argparse, json, os, random, time

# 纯国内 API：清掉本地 SOCKS 代理，让 run_high_low_split 的默认 httpx client 直连
# （它未设 trust_env=False；本脚本只连 MiniMax，全程直连正确）
for _v in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_v, None)
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_high_low_split as R  # 同目录，可 import（有 __main__ 守卫、无副作用）
import wp_common as wp

REPO = Path(__file__).resolve().parent.parent
BATCH = 50  # consolidation 批大小


def build_args():
    """复用 split 的默认 arg，覆盖 model/temp/tokenizer。R.parse_args() 读 sys.argv，临时置空取默认。"""
    import sys
    old = sys.argv
    sys.argv = ["run_full_extraction"]
    try:
        a = R.parse_args()
    finally:
        sys.argv = old
    a.model = "MiniMax-M2.7"  # 标准版：价格是 highspeed 一半，效果同（官方）
    a.temperature = 0.0
    a.tokenizer = "tiktoken"
    a.tiktoken_encoding = "cl100k_base"
    a.stage_max_completion_tokens = 8192  # 给 consolidation 输出留足
    a.stage_json_retries = 2
    return a


def build_tight_prompt(prepared, window) -> str:
    """V-tight：user-fact-first 抽取。同一脚手架（TARGET/CONTEXT_OVERLAP/schema/时间规则），
    规则改为：只抽与该用户绑定的 durable 事实；换名测试排除世界知识；工件内容压成一条交互事实。
    依据 Phase A 噪声归因（世界知识 74.2% / 工件 11.4%）。
    2026-07-12 三件套修订（RECALL_AUDIT 预登记 + codex 六审 D2 改道）：规则 3 采纳推荐内容化、
    规则 6 枚举保护、规则 12 相对日期归一化。"""
    return (
        "System:\n"
        "You extract durable USER-BOUND memory facts from a conversation window, for a personal agent memory store.\n"
        "Return JSON only. Do not answer any user question.\n\n"
        "Rules:\n"
        "1. Extract ONLY facts tied to THIS specific user: profile, preferences, constraints, health, relationships, "
        "possessions, experiences, events, plans, commitments, habits, and decisions.\n"
        "2. NAME-SWAP TEST: if the statement would remain true with this user replaced by anyone else "
        "(movie plots, recipes, product features, tutorials, general advice, world facts), DO NOT extract it.\n"
        "3. DO include assistant-stated user matters (bookings made for the user, actions taken on the user's behalf). "
        "ADOPTED-RECOMMENDATION RULE: when the user explicitly adopts, acts on, or follows up on an assistant recommendation "
        "or factual answer, extract the recommendation content itself as a user-bound fact, preserving its specific entities, "
        "names and numbers (e.g. \"User decided to use Pilsner beer for the Seco de Cordero recipe, as the assistant recommended\").\n"
        "4. For assistant-generated artifacts (stories, emails, code, lists) and topic discussions: do NOT extract their content; "
        "you MAY extract ONE compact interaction fact per artifact/topic (e.g. \"User asked the assistant to draft a folk tale about a kingdom\", "
        "\"User discussed beer brewing with the assistant\") when it reveals the user's activity or interest.\n"
        "5. Extract atomic, self-contained facts; split independent facts into separate memories; do not merge unrelated attributes.\n"
        "6. ENUMERATION PROTECTION: when the user enumerates several same-kind items in parallel (magazines read, gifts bought, "
        "courses taken, places visited), extract EVERY enumerated item — never keep only a subset of the list.\n"
        "7. Preserve concrete numbers, dates, quantities, names, and identifiers that belong to USER facts.\n"
        "8. It is CORRECT to return an empty list when the TARGET contains no user-bound durable facts. Most windows of "
        "assistant explanation should yield zero or one interaction fact.\n"
        "9. Actively extract only from the TARGET region.\n"
        "10. Use CONTEXT_OVERLAP only to resolve pronouns, ellipsis, negation, conditions, or time expressions in TARGET.\n"
        "11. Each memory must include at least one TARGET EvidenceUnit ID.\n"
        "12. Preserve temporal anchors (last weekend, two weeks ago, latest) in memory_text when they affect ordering or counts. "
        "RELATIVE-DATE NORMALIZATION: expressions like \"next Wednesday\", \"one month ago\", \"last weekend\" MUST be resolved "
        "against session_date into an absolute date written into event_time; keep the original relative phrase in memory_text "
        "only when it affects meaning.\n"
        "13. event_time must be one of: YYYY-MM-DD, YYYY-MM, as_of YYYY-MM-DD, before YYYY-MM-DD, after YYYY-MM-DD, unknown, ambiguous.\n\n"
        f"User:\nsession_id: {window.session_id}\nsession_date: {window.session_date}\nwindow_id: {window.window_id}\n\n"
        f"Conversation window:\n{R.render_window(prepared, window)}\n\n"
        "Output schema:\n"
        '{"memories":[{"memory_text":"Atomic self-contained user-bound fact.","event_time":"unknown","evidence_unit_ids":["T003.U001"]}]}'
    )


def extract_full(args, prepared, client, cache_dir, window_workers=6, variant="wide"):
    """遍历全部窗口抽取 raw candidates（去掉 answer-session 过滤）。窗口级并行。"""
    def do_window(window):
        try:
            if variant == "tight":
                prompt = build_tight_prompt(prepared, window)
                stage = "candidate_tight"
            else:
                prompt = R.build_candidate_prompt(prepared, window)
                stage = "candidate"
            payload = R.call_json_stage(args, client, cache_dir, stage,
                                        prepared["question_id"], window.window_id, prompt)
        except Exception:  # noqa: BLE001 — 单窗口失败不杀整题，记数
            return [], True
        out = []
        for mem in payload.get("memories", []) or []:
            if not isinstance(mem, dict):
                continue
            eids = R.string_list(mem.get("evidence_unit_ids"))
            if not R.has_target_anchor(eids, window):
                continue
            text = str(mem.get("memory_text") or "").strip()
            if not text:
                continue
            srefs = R.build_source_refs(prepared, window, eids)
            mts = sorted({str(r["session_date"]) for r in srefs})
            out.append({"memory_text": text,
                        "time_info": {"mention_times": mts,
                                      "event_time": R.normalize_event_time(mem.get("event_time"))},
                        "source_refs": srefs})
        return out, False
    raws, win_errs = [], 0
    with ThreadPoolExecutor(max_workers=window_workers) as ex:
        for cands, err in ex.map(do_window, prepared["windows"]):
            raws.extend(cands)
            if err:
                win_errs += 1
    for i, r in enumerate(raws, 1):
        r["raw_candidate_id"] = f"raw_{i}"
    return raws, win_errs


import re as _re


def _norm_text(t: str) -> str:
    """归一化：小写、去标点、collapse 空白。用于确定性去重。"""
    return _re.sub(r"\s+", " ", _re.sub(r"[^\w\s]", "", t.lower())).strip()


def consolidate_deterministic(raws, qid):
    """确定性去重（Method §4 的"确定性信号先合并"）：按归一化 memory_text 合并，union source_refs。
    秒级、零 LLM 调用。mention-count proxy = 合并后 distinct source session 数。
    覆盖"同一事实跨 session 逐字/近逐字重复"这一 mention frequency 主信号；
    差异措辞的语义等价（需 LLM）留待 pilot 用 proxy vs split-mf 的 Spearman 评估是否够。"""
    groups: dict[str, list] = {}
    for r in raws:
        groups.setdefault(_norm_text(r["memory_text"]), []).append(r)
    canon = []
    for i, (_, grp) in enumerate(sorted(groups.items()), 1):
        rep = max(grp, key=lambda r: len(r["memory_text"]))  # 取最长表述为代表
        srefs = R.dedup_dicts([sr for r in grp for sr in r["source_refs"]])
        mts = sorted({str(s["session_date"]) for s in srefs})
        canon.append({"memory_fact_id": f"{qid}.m{i:03d}", "memory_text": rep["memory_text"],
                      "time_info": {"mention_times": mts, "event_time": rep["time_info"]["event_time"]},
                      "source_refs": srefs})
    return canon, "deterministic"


def _rekey(cands):
    out = []
    for i, c in enumerate(cands, 1):
        out.append({"raw_candidate_id": f"L_{i}", "memory_text": c["memory_text"],
                    "time_info": c["time_info"], "source_refs": c["source_refs"]})
    return out


def _consolidate_batches(args, prepared, items, client, cache_dir, workers=4):
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(lambda b: R.consolidate_candidates(args, prepared, b, client, cache_dir), batches):
            out.extend(res)
    return out


def consolidate_batched(args, prepared, raws, client, cache_dir):
    """两级并行：候选 <=BATCH 单次；否则分批 consolidate（并行）再对代表二次 consolidate（消跨批重复）。"""
    if len(raws) <= BATCH:
        return R.consolidate_candidates(args, prepared, raws, client, cache_dir), "single"
    level1 = _consolidate_batches(args, prepared, raws, client, cache_dir)
    pseudo = _rekey(level1)
    if len(pseudo) <= BATCH:
        return R.consolidate_candidates(args, prepared, pseudo, client, cache_dir), "two-level"
    return _consolidate_batches(args, prepared, pseudo, client, cache_dir), "two-level-partial"


def build_store(qid, idx, args, client, tokenizer, cache_dir, variant="wide"):
    record = idx[qid]
    prepared = R.prepare_record(record, args, tokenizer)
    raws, win_errs = extract_full(args, prepared, client, cache_dir, variant=variant)
    canon, mode = consolidate_deterministic(raws, prepared["question_id"])
    for c in canon:
        refs = c.get("source_refs", [])
        sess = sorted({r["session_id"] for r in refs})
        st = sorted({(r["session_id"], r["turn_index"]) for r in refs})
        c["mention_count_proxy"] = len(st)        # distinct (session,turn) 数——对齐 split 的 mention-event 口径
        c["source_session_ids"] = sess
        c["source_st"] = [[s, t] for s, t in st]  # turn 级来源，供 consolidation 合并后重算 proxy
        c["source_ref_count"] = len(refs)
    store_tokens = sum(wp.n_tokens(c["memory_text"]) for c in canon)
    return {
        "question_id": qid,
        "question_type": record["question_type"],
        "n_windows": len(prepared["windows"]),
        "n_window_errors": win_errs,
        "n_raw": len(raws),
        "n_canonical": len(canon),
        "consolidation_mode": mode,
        "store_tokens": store_tokens,
        "canonical": [{"memory_fact_id": c["memory_fact_id"], "memory_text": c["memory_text"],
                       "time_info": c["time_info"], "mention_count_proxy": c["mention_count_proxy"],
                       "source_ref_count": c["source_ref_count"],
                       "source_session_ids": c["source_session_ids"],
                       "source_st": c["source_st"]} for c in canon],
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=REPO / "results" / "p0_pilot")
    p.add_argument("--pilot", action="store_true", help="用 seed=42 分层 99 题子集（同天花板/地板）")
    p.add_argument("--variant", choices=["wide", "tight"], default="wide")
    p.add_argument("--question-id", action="append", default=[])
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=2)  # 题级；每题内窗口/批再并行 → 峰值 ~12
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    cli = parse_args()
    stores_dir = cli.output_dir / "stores"
    cache_dir = cli.output_dir / "llm_cache"
    stores_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    args = build_args()
    tokenizer = R.make_tokenizer(args.tokenizer, args.tiktoken_encoding)
    rate = R.ApiRateLimiter(200)
    client = R.MiniMaxChatClient(api_key=wp.load_keys()["minimax"], base_url=R.MINIMAX_BASE_URL,
                                 timeout=600, max_retries=3, retry_base_seconds=2.0,
                                 service_tier=None, rate_limiter=rate)

    idx = wp.load_longmemeval()
    split = wp.load_split_labels()
    qids = list(idx.keys())
    if cli.pilot:
        rng = random.Random(cli.seed)
        by = defaultdict(list)
        for q in qids:
            by[split.get(q, "ambiguous")].append(q)
        sub = []
        for sl in ["low", "mixed", "high", "abstention"]:
            k = round(100 * len(by[sl]) / 500)
            sub += rng.sample(by[sl], min(k, len(by[sl])))
        qids = sub
    if cli.question_id:
        want = set(cli.question_id)
        qids = [q for q in qids if q in want]
    if cli.limit:
        qids = qids[:cli.limit]

    done = set()
    if cli.resume:
        done = {p.stem for p in stores_dir.glob("*.json")}
    todo = [q for q in qids if q not in done]
    print(f"P0 抽取：总 {len(qids)}，已完成 {len(done)}，待跑 {len(todo)}（model={args.model}）", flush=True)

    errs = 0
    t0 = time.time()

    def work(qid):
        try:
            store = build_store(qid, idx, args, client, tokenizer, cache_dir, variant=cli.variant)
            (stores_dir / f"{qid}.json").write_text(json.dumps(store, ensure_ascii=False))
            return qid, store["n_raw"], store["n_canonical"], None
        except Exception as exc:  # noqa: BLE001
            return qid, 0, 0, f"{type(exc).__name__}: {str(exc)[:150]}"

    with ThreadPoolExecutor(max_workers=cli.concurrency) as pool:
        futs = [pool.submit(work, q) for q in todo]
        n = 0
        for fu in as_completed(futs):
            qid, nr, nc, err = fu.result()
            n += 1
            if err:
                errs += 1
                print(f"  [ERR] {qid}: {err}", flush=True)
            if n % 10 == 0 or err:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s, err={errs}) 最新 {qid}: raw={nr} canon={nc}", flush=True)

    # manifest
    stores = [json.loads(p.read_text()) for p in sorted(stores_dir.glob("*.json"))]
    manifest = {
        "n_stores": len(stores), "n_error_this_run": errs,
        "model": args.model, "pilot": cli.pilot, "seed": cli.seed,
        "totals": {
            "mean_n_raw": round(sum(s["n_raw"] for s in stores) / max(1, len(stores)), 1),
            "mean_n_canonical": round(sum(s["n_canonical"] for s in stores) / max(1, len(stores)), 1),
            "mean_store_tokens": round(sum(s["store_tokens"] for s in stores) / max(1, len(stores)), 1),
            "consolidation_modes": dict(_count(s["consolidation_mode"] for s in stores)),
        },
    }
    (cli.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\n完成 {len(stores)} 个 store，err_this_run={errs}")
    print(f"  mean raw={manifest['totals']['mean_n_raw']} canonical={manifest['totals']['mean_n_canonical']}"
          f" store_tokens={manifest['totals']['mean_store_tokens']}")
    print(f"  consolidation modes: {manifest['totals']['consolidation_modes']}")
    if errs:
        print(f"  ⚠️ err={errs}（配额可能耗尽；刷新后 --resume 续跑）")
    print(f"saved -> {stores_dir}/ + manifest.json")


def _count(it):
    from collections import Counter
    return Counter(it)


if __name__ == "__main__":
    main()
