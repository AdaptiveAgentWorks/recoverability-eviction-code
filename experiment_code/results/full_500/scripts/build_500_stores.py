"""500 全量 store 构造(vtight3 prompt, commit f9bd466 版)。
通路与回归一致: tight 抽取 -> deterministic 去重 -> LLM 两级 consolidation(M2.7)。
resume: stores/ 已有则跳过; 单题失败进 errors.jsonl 不杀全局; 10 题回归 store 直接复用(同 prompt 同通路)。
运行: uv run python results/full_500/scripts/build_500_stores.py (key 由 wp_common.load_keys() 运行时加载)"""
import json, os, glob, sys, time, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
for v in ("all_proxy","ALL_PROXY","http_proxy","HTTP_PROXY","https_proxy","HTTPS_PROXY"): os.environ.pop(v,None)
sys.path.insert(0,os.environ.get("WP_ROOT", ".")+"/experiments")
import run_high_low_split as R
import run_full_extraction as F
import wp_common as wp
ROOT=os.environ.get("WP_ROOT", ".")+"/results/full_500"
OUT=Path(ROOT); (OUT/"stores").mkdir(parents=True, exist_ok=True)
CACHE=OUT/"llm_cache"; CACHE.mkdir(exist_ok=True)
args=F.build_args()
F.BATCH=25  # batch=50 的合并输出+思考链顶破 8192 上限 -> JSON 截断死循环; pilot 验证 25 可行
PHASE_TIMEOUT=300 if os.environ.get("WP_PHASE","full")=="extract" else 600  # 服务端吞吐 ~0.5次/s 定死, 并发只影响延迟: 32 并发 -> 预期 ~75s/call
client=R.MiniMaxChatClient(api_key=wp.load_keys()["minimax"], base_url=R.MINIMAX_BASE_URL,
    timeout=PHASE_TIMEOUT, max_retries=3, retry_base_seconds=2.0, service_tier=None, rate_limiter=R.ApiRateLimiter(2000),
    fallback_api_key=wp.load_keys().get("minimax_2"))
# 2026-07-12 实测: 订阅套餐无限速(48 并发 0 错、中位 2.7s), 旧"免费档 20 RPM"假设作废
tokenizer=R.make_tokenizer(args.tokenizer, args.tiktoken_encoding)
idx=wp.load_longmemeval()
# 轻重分级: consolidation 是长输出重调用, 服务端按 key 排队, 并发一高就超时风暴 -> 全局限 8 路
import threading
_cons_sem=threading.BoundedSemaphore(16)
_orig_cons=R.consolidate_candidates
def _guarded_cons(*a,**k):
    with _cons_sem: return _orig_cons(*a,**k)
R.consolidate_candidates=_guarded_cons
REG=os.environ.get("WP_ROOT", ".")+"/results/p0_pilot/vtight3_regression/stores"
for f in glob.glob(f"{REG}/*.json"):
    dst=OUT/"stores"/Path(f).name
    if not dst.exists(): shutil.copy(f,dst)
def retry_cons(fn, tries=4):
    last=None
    for a in range(tries):
        try: return fn()
        except Exception as e: last=e; time.sleep(8*(a+1))
    raise last
PHASE=os.environ.get("WP_PHASE","full")   # extract=只磨抽取窗口进缓存(晚高峰友好); full=完整构造
def one(qid):
    dst=OUT/"stores"/f"{qid}.json"
    if dst.exists(): return "skip"
    t0=time.time()
    record=idx[qid]
    prepared=R.prepare_record(record, args, tokenizer)
    raws,win_errs=F.extract_full(args, prepared, client, CACHE, window_workers=4, variant="tight")
    if PHASE=="extract":
        return f"{qid}: EXTRACTED raw {len(raws)}, win_err={win_errs}, {time.time()-t0:.0f}s"
    det,_=F.consolidate_deterministic(raws, qid)
    items=[{"raw_candidate_id":f"r{i}","memory_text":c["memory_text"],"time_info":c["time_info"],
            "source_refs":c["source_refs"]} for i,c in enumerate(det,1)]
    lvl2,mode=retry_cons(lambda: F.consolidate_batched(args, prepared, items, client, CACHE))
    canonical=[]
    for i,c in enumerate(lvl2,1):
        refs=c.get("source_refs",[]) or []
        st=sorted({(r["session_id"],r.get("turn_index")) for r in refs})
        canonical.append({"memory_fact_id":f"{qid}.c{i:03d}","memory_text":c["memory_text"],
            "time_info":c["time_info"],"mention_count_proxy":len(st),
            "source_session_ids":sorted({x[0] for x in st}),"source_st":[[a,b] for a,b in st]})
    store={"question_id":qid,"question_type":record["question_type"],"n_windows":len(prepared["windows"]),
           "n_window_errors":win_errs,"n_raw":len(raws),"n_canonical":len(canonical),
           "consolidation_mode":f"det+{mode}","prompt_version":"vtight3-2026-07-12",
           "store_tokens":sum(wp.n_tokens(c["memory_text"]) for c in canonical),"canonical":canonical}
    tmp=str(dst)+".tmp"; json.dump(store, open(tmp,"w"), ensure_ascii=False); os.replace(tmp,dst)
    return f"{qid}: raw {len(raws)} -> canon {len(canonical)}, {store['store_tokens']} tok, win_err={win_errs}, {time.time()-t0:.0f}s"
qids=sorted(idx)
done={Path(f).stem for f in glob.glob(str(OUT/"stores/*.json"))}
todo=[q for q in qids if q not in done]
print(f"500 构造: 共 {len(qids)}, 已有 {len(done)}, 待建 {len(todo)}", flush=True)
nerr=0; t0=time.time(); ndone=0
with ThreadPoolExecutor(max_workers=(8 if PHASE=="extract" else 10)) as ex:  # extract 8x4=32; full 10 题 x 合并信号量16
    futs={ex.submit(one,q):q for q in todo}
    for fu in as_completed(futs):
        q=futs[fu]
        try:
            msg=fu.result(); ndone+=1
            if msg!="skip" and ndone%5==0:
                el=time.time()-t0
                print(f"  [{ndone}/{len(todo)}] {msg} | 累计 {el/60:.0f}min, ETA {el/max(1,ndone)*(len(todo)-ndone)/3600:.1f}h", flush=True)
        except Exception as e:
            nerr+=1
            with open(OUT/"errors.jsonl","a") as f: f.write(json.dumps({"qid":q,"err":str(e)[:300]})+"\n")
            print(f"  ERR [{q}]: {str(e)[:120]}", flush=True)
print(f"BUILD DONE: ok={ndone}, n_error={nerr} (errors.jsonl); resume 重跑同脚本即可", flush=True)
