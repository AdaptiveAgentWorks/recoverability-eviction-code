"""session-summary baseline QA 行: 读 stores_ss(整 store 无淘汰, 压缩在构造端),
mode=session_summary, budget=1.0, 渲染/判分与主 runner 同款, 写入同一 qa_predictions.jsonl。
断点: 同键去重跳过。运行: nohup caffeinate -is uv run python results/full_500/scripts/qa_ss.py"""
import json, os, glob, sys, re, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
for v in ("all_proxy","ALL_PROXY","http_proxy","HTTP_PROXY","https_proxy","HTTPS_PROXY"): os.environ.pop(v,None)
sys.path.insert(0,os.environ.get("WP_ROOT", ".")+"/experiments")
import wp_common as wp
ROOT=Path(os.environ.get("WP_ROOT", ".")+"/results/full_500")
PRED=ROOT/"qa_rows"/"qa_predictions.jsonl"
ERRS=ROOT/"qa_rows"/"errors_ss_qa.jsonl"
stores={}
for f in glob.glob(str(ROOT/"stores_ss/*.json")):
    s=json.load(open(f)); stores[s["question_id"]]=s
idx=wp.load_longmemeval()
split=wp.load_split_labels()
ev={}
for line in open(os.environ.get("WP_ROOT", ".")+"/results/high_low_split/final/clean25_operand6_merged/predictions.jsonl"):
    r=json.loads(line); ev[r["question_id"]]=[em["memory_text"] for em in r.get("essential_evidence_memories") or []]
def cw(t):
    stop={'the','a','an','of','to','in','on','at','for','with','and','or','is','was','were','their','they','user','has','have','had','it','its','that','this'}
    return {w for w in re.findall(r'[a-z0-9]+',t.lower()) if w not in stop and len(w)>2}
def _norm(t):
    t=re.sub(r"[*_`~]", "", t.lower()); t=re.sub(r"[^\w\s$%.]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
def gold_terms(rec):
    a=_norm(str(rec.get("answer",""))).rstrip(".")
    return [a] if a and len(a)<=40 else []
def info_survival(qid):
    cs=stores[qid]["canonical"]; hit=tot=0
    for em in ev.get(qid,[]):
        ewd=cw(em)
        if not ewd: continue
        # 分母口径: 主 store(vtight)可匹配的 essential —— 与主 runner 可比
        tot+=1
        if max((len(ewd&cw(c["memory_text"]))/len(ewd) for c in cs), default=0)>=0.6: hit+=1
    return hit,tot
def qa_one(qid):
    s=stores[qid]
    ctx="\n".join(f"- [{(c['time_info'].get('mention_times') or ['?'])[0]}] {c['memory_text']}" for c in s["canonical"])
    rec=wp.make_record(qid, idx)
    hyp=wp.answer("deepseek-v4-pro", wp.build_qa_prompt(ctx, rec["question_date"], rec["question"]), max_completion_tokens=8192)
    jl=wp.judge(rec["question_type"],rec["question"],rec["answer"],hyp,rec["is_abstention"])
    gt=gold_terms(rec)
    cg=(any(g in _norm(hyp) for g in gt)) if gt else None
    label=bool(jl) and (cg is not False)
    surv,tot=info_survival(qid)
    return {"mode":"session_summary","budget":1.0,"seed":0,"question_id":qid,"split":split.get(qid),
            "question_type":rec["question_type"],"is_abstention":rec["is_abstention"],
            "judge":bool(jl),"contains_gold":cg,"label":label,"surv":surv,"surv_tot":tot,
            "n_keep":s["n_canonical"],"n_canon":s["n_canonical"],"store_tokens":s["store_tokens"],"hyp":hyp[:200]}
done=set()
for line in open(PRED):
    r=json.loads(line); done.add((r["question_id"],r["mode"],r["budget"],r["seed"]))
todo=[q for q in sorted(stores) if (q,"session_summary",1.0,0) not in done]
print(f"ss QA: {len(stores)} store, 待跑 {len(todo)}", flush=True)
n_err=0; t0=time.time(); n=0
with ThreadPoolExecutor(max_workers=6) as ex:
    futs={ex.submit(qa_one,q):q for q in todo}
    for fu in as_completed(futs):
        q=futs[fu]
        try:
            row=fu.result()
            with open(PRED,"a") as f: f.write(json.dumps(row,ensure_ascii=False)+"\n")
        except Exception as e:
            n_err+=1
            with open(ERRS,"a") as f: f.write(json.dumps({"qid":q,"err":str(e)[:200]})+"\n")
        n+=1
        if n%100==0: print(f"  {n}/{len(todo)} ({time.time()-t0:.0f}s, err={n_err})", flush=True)
print(f"SS QA DONE: n_error={n_err}", flush=True)
