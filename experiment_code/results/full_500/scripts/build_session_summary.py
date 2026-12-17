"""session-summary baseline 构造: 每 session 一条 <=60 token 摘要(M2.7), store=摘要串联(同 canonical schema)。
压缩比由摘要长度决定(预计 ~2.5-3K tok/store, 介于 safe_first 两预算点之间, Pareto 图单点)。
resume: 逐 session 缓存; 单题失败进 errors 不杀全局。双 key 故障切换。
运行: nohup caffeinate -is uv run python results/full_500/scripts/build_session_summary.py"""
import json, os, glob, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
for v in ("all_proxy","ALL_PROXY","http_proxy","HTTP_PROXY","https_proxy","HTTPS_PROXY"): os.environ.pop(v,None)
sys.path.insert(0,os.environ.get("WP_ROOT", ".")+"/experiments")
import run_high_low_split as R
import wp_common as wp
ROOT=Path(os.environ.get("WP_ROOT", ".")+"/results/full_500")
OUT=ROOT/"stores_ss"; OUT.mkdir(exist_ok=True)
CACHE=ROOT/"llm_cache_ss"; CACHE.mkdir(exist_ok=True)
old=sys.argv; sys.argv=["x"]; args=R.parse_args(); sys.argv=old
args.model="MiniMax-M2.7"; args.temperature=0.0; args.stage_max_completion_tokens=4096; args.stage_json_retries=2
client=R.MiniMaxChatClient(api_key=wp.load_keys()["minimax"], base_url=R.MINIMAX_BASE_URL,
    timeout=300, max_retries=3, retry_base_seconds=2.0, service_tier=None, rate_limiter=R.ApiRateLimiter(2000),
    fallback_api_key=wp.load_keys().get("minimax_2"))
idx=wp.load_longmemeval()
PROMPT=("System:\nYou summarize one conversation session for a personal memory store. Return JSON only.\n"
    "Rules: 1. AT MOST 60 tokens. 2. Prioritize user-specific facts (plans, preferences, events, decisions) "
    "and key assistant deliverables. 3. Telegraphic style; keep names, numbers, dates. 4. No meta commentary.\n\n"
    "User:\nsession_date: {sdate}\n\nSession:\n{body}\n\n"
    'Output schema:\n{{"summary":"..."}}')
def retry(fn,n=4):
    last=None
    for a in range(n):
        try: return fn()
        except R.StageJsonError: raise
        except Exception as e:
            last=e; msg=str(e).lower()
            time.sleep(120*(a+1) if ("quota" in msg or "429" in msg or "rate" in msg) else 6*(a+1))
    raise last
def one(qid):
    dst=OUT/f"{qid}.json"
    if dst.exists(): return "skip"
    t0=time.time()
    rec=wp.make_record(qid, idx)
    items=[]
    def sess_one(k):
        sid=rec["haystack_session_ids"][k]; sdate=rec["haystack_dates"][k]; sess=rec["haystack_sessions"][k]
        body="\n".join(f"{t.get('role')}: {str(t.get('content'))[:500]}" for t in sess)
        try:
            payload=retry(lambda: R.call_json_stage(args,client,CACHE,"ss",qid,sid,PROMPT.format(sdate=sdate,body=body)))
            s=str(payload.get("summary","")).strip()
        except Exception:
            return None   # 拒答/失败 session 显式置空(store 缺此 session 摘要)
        if not s: return None
        if len(s.split())>80: s=" ".join(s.split()[:80])
        return {"memory_text":s,"time_info":{"mention_times":[sdate],"event_time":"unknown"},
                "session_id":sid}
    with ThreadPoolExecutor(max_workers=5) as ex:
        for r_ in ex.map(sess_one, range(len(rec["haystack_sessions"]))):
            if r_: items.append(r_)
    canonical=[{"memory_fact_id":f"{qid}.s{i:03d}","memory_text":it["memory_text"],"time_info":it["time_info"],
                "mention_count_proxy":1,"source_session_ids":[it["session_id"]],"source_st":[]} for i,it in enumerate(items,1)]
    store={"question_id":qid,"question_type":idx[qid]["question_type"],"n_sessions":len(rec["haystack_sessions"]),
           "n_summarized":len(items),"prompt_version":"ss60-2026-07-17",
           "store_tokens":sum(wp.n_tokens(c["memory_text"]) for c in canonical),"n_canonical":len(canonical),
           "consolidation_mode":"session-summary","canonical":canonical}
    tmp=str(dst)+".tmp"; json.dump(store, open(tmp,"w"), ensure_ascii=False); os.replace(tmp,dst)
    return f"{qid}: {len(items)}/{len(rec['haystack_sessions'])} sess, {store['store_tokens']} tok, {time.time()-t0:.0f}s"
qids=sorted(idx)
done={Path(f).stem for f in glob.glob(str(OUT/"*.json"))}
todo=[q for q in qids if q not in done]
print(f"session-summary 构造: 共 {len(qids)}, 已有 {len(done)}, 待建 {len(todo)}", flush=True)
nerr=0; t0=time.time(); nd=0
with ThreadPoolExecutor(max_workers=6) as ex:
    futs={ex.submit(one,q):q for q in todo}
    for fu in as_completed(futs):
        q=futs[fu]
        try:
            msg=fu.result(); nd+=1
            if msg!="skip" and nd%10==0:
                el=time.time()-t0
                print(f"  [{nd}/{len(todo)}] {msg} | ETA {el/max(1,nd)*(len(todo)-nd)/3600:.1f}h", flush=True)
        except Exception as e:
            nerr+=1
            with open(ROOT/"errors_ss.jsonl","a") as f: f.write(json.dumps({"qid":q,"err":str(e)[:200]})+"\n")
print(f"SS BUILD DONE: ok={nd}, n_error={nerr}", flush=True)
