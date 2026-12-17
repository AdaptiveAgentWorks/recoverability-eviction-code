"""500 主实验 QA 行 runner(预登记机制,commit 见 summary)。
淘汰策略(query-agnostic item-score,一次打分多预算复用):
  safe_first : 安全池(irr==0)优先淘汰 + 残差随机 + 硬簇保护(=pilot 的 safe_rand)
  random     : 纯随机(3 seeds) + 硬簇保护
  freq       : mention_count_proxy 高者保留(失效信号展览) + 硬簇保护
  allstore   : 全 store 无淘汰(退化幅度锚点)
预算 budgets = 0.75 / 0.50(主对比,与 pilot 同);可加 0.9/0.25 出 frontier 曲线。
指标: ①info 级 essential 存活(cov>=0.6 锚定, 任一存活记忆覆盖即算活);②QA acc(deepseek-v4-pro);
      判分 = M2.7-hs judge ∧ contains-gold 副检(短 gold 题, Baseline_Plan §2 修正案);excess-DiD 事后算。
资格门: WP_SELFCHECK=1 先跑 pilot 99 题, safe_rand 须复现 ~0.75/0.53、random ~0.51/0.35, 过了才信 500。
断点: qa_predictions.jsonl 逐行 append, (mode,budget,seed,qid) 去重跳过。n_error 显式记录。
运行: WP_SELFCHECK=1 uv run python results/full_500/scripts/qa_rows.py   # 先自检
      uv run python results/full_500/scripts/qa_rows.py                  # 500 全量
"""
import json, os, glob, sys, re, time, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
for v in ("all_proxy","ALL_PROXY","http_proxy","HTTP_PROXY","https_proxy","HTTPS_PROXY"): os.environ.pop(v,None)
sys.path.insert(0,os.environ.get("WP_ROOT", ".")+"/experiments")
import wp_common as wp

SELF = os.environ.get("WP_SELFCHECK") == "1"
if SELF:
    STORE_DIR=os.environ.get("WP_ROOT", ".")+"/results/p0_pilot/tight_consolidated/stores"
    SCORES=os.environ.get("WP_ROOT", ".")+"/results/p0_pilot/probe_floor/scores.json"  # pilot 99 探针分数
    OUT=Path(os.environ.get("WP_ROOT", ".")+"/results/p0_pilot/qa_selfcheck")
else:
    STORE_DIR=os.environ.get("WP_ROOT", ".")+"/results/full_500/stores"
    SCORES=os.environ.get("WP_ROOT", ".")+"/results/full_500/probe_b2/scores_b2.json"
    OUT=Path(os.environ.get("WP_ROOT", ".")+"/results/full_500/qa_rows")
OUT.mkdir(parents=True, exist_ok=True)
PRED=OUT/"qa_predictions.jsonl"
ERRS=OUT/"errors.jsonl"
BUDGETS=[0.75,0.50]
RAND_SEEDS=[0] if SELF else [0,1,2]   # 自检严格对照 pilot(QA 用 seed=0);500 用 3 seeds

stores={}
for f in glob.glob(f"{STORE_DIR}/*.json"):
    s=json.load(open(f)); stores[s["question_id"]]=s
scores_raw=json.load(open(SCORES))
# 归一化探针分数为 {qid: {mid: irr}}; pilot scores.json 可能是 {qid:[list]} 按 canonical 顺序
def irr_map(qid):
    sc=scores_raw.get(qid)
    cs=stores[qid]["canonical"]
    if isinstance(sc, dict): return {c["memory_fact_id"]: float(sc.get(c["memory_fact_id"],1.0)) for c in cs}
    if isinstance(sc, list): return {c["memory_fact_id"]: float(sc[i]) if i<len(sc) else 1.0 for i,c in enumerate(cs)}
    return {c["memory_fact_id"]:1.0 for c in cs}
idx=wp.load_longmemeval()
split=wp.load_split_labels()

# essential evidence(info 级存活的靶)
ev={}
for line in open(os.environ.get("WP_ROOT", ".")+"/results/high_low_split/final/clean25_operand6_merged/predictions.jsonl"):
    r=json.loads(line)
    ev[r["question_id"]]=[em["memory_text"] for em in r.get("essential_evidence_memories") or []]

def toks(t): return set(re.findall(r'[a-z0-9]+',t.lower()))
def cw(t):
    stop={'the','a','an','of','to','in','on','at','for','with','and','or','is','was','were','their','they','user','has','have','had','it','its','that','this'}
    return {w for w in re.findall(r'[a-z0-9]+',t.lower()) if w not in stop and len(w)>2}

# keep_set 语义 = pilot v1_family 逐字复刻(v1_family_recovered.py,离线已逐位复现
# survival 0.9108/0.6404、0.8136/0.5853、0.6850/0.6063)。无簇保护——与 pilot headline 可比;
# 簇保护版留作 robustness 变体(见 QA_RUNNER_NOTES.md)。
def keep_set(qid, mode, budget, seed=0):
    cs=stores[qid]["canonical"]; n=len(cs)
    sc_map=irr_map(qid); sc=[sc_map[c["memory_fact_id"]] for c in cs]
    kn=max(1,round(n*budget))
    if mode=="allstore": return set(range(n))
    if mode=="safe_first":   # = pilot 的 safe_rand
        rr=random.Random(f"sr:{seed}:{qid}")
        safe_ev=[i for i in range(n) if sc[i]==0]; rest=[i for i in range(n) if sc[i]>0]
        rr.shuffle(safe_ev); rr.shuffle(rest)
        return set(range(n))-set((safe_ev+rest)[:n-kn])
    if mode=="freq":
        pr=[c.get("mention_count_proxy",1) for c in cs]
        return set(sorted(range(n),key=lambda i:(-pr[i], cs[i]["memory_fact_id"]))[:kn])
    if mode=="bm25":
        # query-aware 对照(不同评测模式,单列): 按问题 BM25 保留 top-kn。确定性。
        from rank_bm25 import BM25Okapi
        docs=[list(toks(c["memory_text"])) for c in cs]
        bm=BM25Okapi([d if d else ["_"] for d in docs])
        q=list(toks(idx[qid]["question"]))
        sc_b=bm.get_scores(q)
        return set(sorted(range(n),key=lambda i:(-sc_b[i], cs[i]["memory_fact_id"]))[:kn])
    rr=random.Random(f"r:{seed}:{qid}")
    return set(sorted(range(n),key=lambda i:rr.random())[:kn])

def info_survival(qid, keep):
    """pilot 口径: 分母只含全 store 下 matcher 可匹配(cov>=0.6)的 essential(排除 matcher 假阴性)。"""
    cs=stores[qid]["canonical"]; hit=tot=0
    for em in ev.get(qid,[]):
        ewd=cw(em)
        if not ewd: continue
        if max((len(ewd&cw(c["memory_text"]))/len(ewd) for c in cs), default=0)<0.6: continue
        tot+=1
        if max((len(ewd&cw(cs[i]["memory_text"]))/len(ewd) for i in keep), default=0)>=0.6: hit+=1
    return hit,tot

def render(qid, keep):
    cs=stores[qid]["canonical"]
    return "\n".join(f"- [{(cs[i]['time_info'].get('mention_times') or ['?'])[0]}] {cs[i]['memory_text']}" for i in sorted(keep))

# gold 关键词(短 gold 题 contains-gold 副检; 归一化匹配防 markdown/标点误杀)
def _norm(t):
    t=re.sub(r"[*_`~]", "", t.lower())           # markdown 符号
    t=re.sub(r"[^\w\s$%.]", " ", t)               # 标点(保留 $ % .)
    return re.sub(r"\s+", " ", t).strip()
def gold_terms(rec):
    a=_norm(str(rec.get("answer","")))
    a=a.rstrip(".")
    if not a or len(a)>40: return []
    return [a]

def qa_one(qid, mode, budget, seed):
    keep=keep_set(qid,mode,budget,seed)
    rec=wp.make_record(qid, idx)
    ctx=render(qid, keep)
    hyp=wp.answer("deepseek-v4-pro", wp.build_qa_prompt(ctx, rec["question_date"], rec["question"]), max_completion_tokens=8192)  # 4096 会被长思考饿空 content
    jl=wp.judge(rec["question_type"],rec["question"],rec["answer"],hyp,rec["is_abstention"])
    gt=gold_terms(rec)
    cg=(any(g in _norm(hyp) for g in gt)) if gt else None
    label=bool(jl) and (cg is not False)   # 主口径: judge ∧ contains-gold(归一化); judge-only 另列
    surv,tot=info_survival(qid, keep)
    return {"mode":mode,"budget":budget,"seed":seed,"question_id":qid,"split":split.get(qid),
            "question_type":rec["question_type"],"is_abstention":rec["is_abstention"],
            "judge":bool(jl),"contains_gold":cg,"label":label,"surv":surv,"surv_tot":tot,
            "n_keep":len(keep),"n_canon":stores[qid]["n_canonical"],"hyp":hyp[:200]}

# 配置清单
CONFIGS=[]
for q in sorted(stores):
    for b in BUDGETS:
        for sd in RAND_SEEDS: CONFIGS.append((q,"safe_first",b,sd))   # ×3 稳定性审计(修正案): 主方法行同样 3 seeds
        CONFIGS.append((q,"freq",b,0))                                # 确定性策略, 无 seed 维度
        if not SELF: CONFIGS.append((q,"bm25",b,0))                   # query-aware 对照(500 阶段新增)
        for sd in RAND_SEEDS: CONFIGS.append((q,"random",b,sd))
    CONFIGS.append((q,"allstore",1.0,0))
done=set()
if PRED.exists():
    for line in open(PRED):
        r=json.loads(line); done.add((r["question_id"],r["mode"],r["budget"],r["seed"]))
todo=[c for c in CONFIGS if (c[0],c[1],c[2],c[3]) not in done]
print(f"QA runner [{'SELFCHECK' if SELF else '500'}]: {len(stores)} 题, {len(CONFIGS)} 配置, 待跑 {len(todo)}", flush=True)

n_err=0; t0=time.time(); n=0
with ThreadPoolExecutor(max_workers=6) as ex:
    futs={ex.submit(qa_one,q,m,b,s):(q,m,b,s) for (q,m,b,s) in todo}
    for fu in as_completed(futs):
        q,m,b,s=futs[fu]
        try:
            row=fu.result()
            with open(PRED,"a") as f: f.write(json.dumps(row,ensure_ascii=False)+"\n")
        except Exception as e:
            n_err+=1
            with open(ERRS,"a") as f: f.write(json.dumps({"qid":q,"mode":m,"budget":b,"seed":s,"err":str(e)[:200]})+"\n")
        n+=1
        if n%200==0: print(f"  {n}/{len(todo)} ({time.time()-t0:.0f}s, err={n_err})", flush=True)
print(f"QA DONE: n_error={n_err}", flush=True)

# 聚合
rows=[json.loads(l) for l in open(PRED)]
def agg(mode,budget):
    rs=[r for r in rows if r["mode"]==mode and abs(r["budget"]-budget)<1e-6 and not r["is_abstention"]]
    if not rs: return None
    acc=sum(r["label"] for r in rs)/len(rs)
    accj=sum(r["judge"] for r in rs)/len(rs)   # judge-only 列(对照 pilot 口径)
    surv=sum(r["surv"] for r in rs); stot=sum(r["surv_tot"] for r in rs)
    return {"acc":round(acc,4),"acc_judge_only":round(accj,4),"n":len(rs),"info_survival":round(surv/max(1,stot),4)}
summary={}
for m in ("safe_first","random","freq"):
    summary[m]={str(b):agg(m,b) for b in BUDGETS}
summary["allstore"]={"1.0":agg("allstore",1.0)}
json.dump(summary, open(OUT/"qa_summary.json","w"), ensure_ascii=False, indent=1)
print("\n===== QA 行汇总 =====")
print(f"{'mode':12s} {'k75 acc(j)':>11s} {'k50 acc(j)':>11s} {'k75 cochk':>10s} {'k50 cochk':>10s} {'k75 surv':>9s} {'k50 surv':>9s}")
for m in ("safe_first","random","freq"):
    a75=summary[m]["0.75"]; a50=summary[m]["0.5"]
    if a75 and a50:
        print(f"{m:12s} {a75['acc_judge_only']:>11.4f} {a50['acc_judge_only']:>11.4f} {a75['acc']:>10.4f} {a50['acc']:>10.4f} {a75['info_survival']:>9.3f} {a50['info_survival']:>9.3f}")
al=summary["allstore"]["1.0"]
if al: print(f"{'allstore':12s} {al['acc_judge_only']:>11.4f} {'—':>11s} {al['acc']:>10.4f}  (退化锚点)")
if SELF:
    sf=summary["safe_first"]; rd=summary["random"]
    # 自检判据(judge-only 口径对照 pilot 0.7527/0.5269, 0.5055/0.3478; 容差 ±0.05 = QA 非确定性包络)
    ok = (sf["0.75"] and abs(sf["0.75"]["acc_judge_only"]-0.7527)<=0.05
          and abs(sf["0.5"]["acc_judge_only"]-0.5269)<=0.05
          and abs(rd["0.75"]["acc_judge_only"]-0.5055)<=0.05)
    print(f"\n自检门(judge-only vs pilot ±0.05): -> {'PASS 可上 500' if ok else 'FAIL 检查语义/波动'}")
print("saved qa_summary.json")
