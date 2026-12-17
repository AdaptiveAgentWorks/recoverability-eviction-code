"""500 全量探针打分, B2 partial-band 协议(boundary_band/RESULTS.md 采用, commit 40d461e)。
两阶段: ①M2.7 双问全扫(irr_store 用 top-8 词面邻居 basis, irr_world 零上下文);
②任一问 verdict==partial 的 item 进 DS(deepseek-v4-pro/Ark)复核, 该问以 DS 为准。
irr = min(IRR[store], IRR[world]); 一次打分多预算复用(query-agnostic item score)。
resume: 逐 item 缓存; n_error 显式记录, 清零前分数不作数。
运行: uv run python results/full_500/scripts/probe_500_b2.py (WP_STAGE=m27|ds 分阶段跑)"""
import json, os, glob, sys, re, time, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
for v in ("all_proxy","ALL_PROXY","http_proxy","HTTP_PROXY","https_proxy","HTTPS_PROXY"): os.environ.pop(v,None)
sys.path.insert(0,os.environ.get("WP_ROOT", ".")+"/experiments")
import run_high_low_split as R
import wp_common as wp
ROOT=Path(os.environ.get("WP_ROOT", ".")+"/results/full_500")
OUT=ROOT/"probe_b2"; (OUT/"llm_cache").mkdir(parents=True, exist_ok=True); (OUT/"ds_cache").mkdir(exist_ok=True)
STAGE=os.environ.get("WP_STAGE","m27")
IRR={"full":0.0,"partial":0.5,"none":1.0}
old=sys.argv; sys.argv=["x"]; args=R.parse_args(); sys.argv=old
args.model="MiniMax-M2.7"; args.temperature=0.0; args.stage_max_completion_tokens=4096; args.stage_json_retries=2
# 双 key 分片并行: WP_KEY 钉 key(另一把作 fallback), WP_SHARD=i/n 按 item 序号取模分片
_PIN=os.environ.get("WP_KEY","minimax")
_OTHER="minimax_2" if _PIN=="minimax" else "minimax"
client=R.MiniMaxChatClient(api_key=wp.load_keys()[_PIN], base_url=R.MINIMAX_BASE_URL,
    timeout=600, max_retries=3, retry_base_seconds=2.0, service_tier=None, rate_limiter=R.ApiRateLimiter(2000),
    fallback_api_key=wp.load_keys().get(_OTHER))
def toks(t): return set(re.findall(r'[a-z0-9]+',t.lower()))
STORE_P=("System:\nYou judge whether a target memory fact is recoverable from a set of basis memory facts.\n"
    "Return JSON only. Judge ONLY from the basis facts; do NOT use outside/world knowledge.\n\nRules:\n"
    "1. recoverable=full only if the basis entails ALL key content of the target.\n"
    "2. recoverable=partial if the main fact is derivable but a key detail is missing.\n"
    "3. recoverable=none otherwise.\n\n"
    "User:\ntarget_memory: {t}\n\nbasis_memories:\n{b}\n\n"
    'Output schema:\n{{"recoverable":"full | partial | none"}}')
WORLD_P=("System:\nYou judge whether a memory fact is reconstructible from GENERAL WORLD KNOWLEDGE alone, with NO user-specific context.\n"
    "Return JSON only.\nRules:\n1. full = entirely generic world knowledge.\n2. partial = mostly generic, minor user binding.\n"
    "3. none = specific to one user's life.\n\nUser:\ntarget_memory: {t}\n\n"
    'Output schema:\n{{"recoverable":"full | partial | none"}}')
def retry(fn,n=5):
    last=None
    for a in range(n):
        try: return fn()
        except R.StageJsonError: raise
        except Exception as e:
            last=e; msg=str(e).lower()
            time.sleep(120*(a+1) if ("quota" in msg or "insufficient" in msg or "429" in msg) else 8*(a+1))
    raise last
stores={}
for f in glob.glob(str(ROOT/"stores/*.json")):
    s=json.load(open(f)); stores[s["question_id"]]=s
items=[]
for q in sorted(stores):
    cs=stores[q]["canonical"]
    for i,c in enumerate(cs):
        et=toks(c["memory_text"])
        nb=[x["memory_text"] for x in sorted((x for j,x in enumerate(cs) if j!=i),
             key=lambda x:-len(et&toks(x["memory_text"])))[:8]]
        items.append((q,c["memory_fact_id"],c["memory_text"],nb))
_SH=os.environ.get("WP_SHARD")
if _SH and STAGE=="m27":
    i_,n_=map(int,_SH.split("/"))
    items=[it for j,it in enumerate(items) if j%n_==i_]
print(f"probe B2 [{STAGE}] key={_PIN} shard={_SH}: {len(stores)} stores, {len(items)} items", flush=True)
errs=[]
if STAGE=="m27":
    def one(it):
        q,mid,txt,nb=it
        try:
            vs=str(retry(lambda: R.call_json_stage(args,client,OUT/"llm_cache","pb_store",q,mid,STORE_P.format(t=txt,b="\n".join(f"- {x}" for x in nb)))).get("recoverable","none")).lower()
            vw=str(retry(lambda: R.call_json_stage(args,client,OUT/"llm_cache","pb_world",q,f"{mid}:w",WORLD_P.format(t=txt))).get("recoverable","none")).lower()
            return None
        except Exception as e: return {"qid":q,"mid":mid,"err":str(e)[:200]}
    t0=time.time(); n=0
    with ThreadPoolExecutor(max_workers=24) as ex:
        for r in ex.map(one, items):
            n+=1
            if r: errs.append(r)
            if n%1000==0: print(f"  m27 {n}/{len(items)} ({time.time()-t0:.0f}s, err={len(errs)})", flush=True)
else:  # ds 阶段: 读 m27 verdict, partial 的问进 DS
    m27={}
    for f in glob.glob(str(OUT/"llm_cache/*.json")):
        try: d=json.load(open(f))
        except Exception: continue
        stg=d.get("stage"); q=d.get("question_id"); key=d.get("key","")
        if stg not in ("pb_store","pb_world"): continue
        v=str((d.get("json") or {}).get("recoverable","none")).lower()
        mid=key[:-2] if stg=="pb_world" and key.endswith(":w") else key
        m27.setdefault((q,mid),{})["world" if stg=="pb_world" else "store"]=v
    from openai import OpenAI
    import httpx
    ark=OpenAI(base_url="https://ark.cn-beijing.volces.com/api/coding/v3", api_key=wp.load_keys()["ark"],
               http_client=httpx.Client(trust_env=False, timeout=600))
    def ds_call(prompt, ck):
        if ck.exists(): return json.load(open(ck))["v"]
        def call():
            r=ark.chat.completions.create(model="deepseek-v4-pro",messages=[{"role":"user","content":prompt}],temperature=0,max_completion_tokens=2048)
            m=re.search(r'\{.*\}',(r.choices[0].message.content or ""),re.S)
            return str(json.loads(m.group(0)).get("recoverable","none")).lower()
        v=retry(call); json.dump({"v":v},open(ck,"w")); return v
    band=[(q,mid,txt,nb,mm) for (q,mid,txt,nb) in items
          if (mm:=m27.get((q,mid),{})) and ("partial" in (mm.get("store"),mm.get("world")))]
    missing=[(q,mid) for (q,mid,txt,nb) in items if not m27.get((q,mid),{}).get("store") or not m27.get((q,mid),{}).get("world")]
    print(f"  band(partial)={len(band)}, m27 缺失={len(missing)} (缺失>0 则先补 m27)", flush=True)
    assert not missing, "m27 阶段未完成"
    def one_ds(it):
        q,mid,txt,nb,mm=it
        try:
            out=dict(mm)
            h=hashlib.sha256((q+mid).encode()).hexdigest()[:40]
            if mm.get("store")=="partial": out["store"]=ds_call(STORE_P.format(t=txt,b="\n".join(f"- {x}" for x in nb)), OUT/"ds_cache"/f"s_{h}.json")
            if mm.get("world")=="partial": out["world"]=ds_call(WORLD_P.format(t=txt), OUT/"ds_cache"/f"w_{h}.json")
            return (q,mid,out,None)
        except Exception as e: return (q,mid,None,str(e)[:200])
    final={}
    t0=time.time(); n=0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for q,mid,out,err in ex.map(one_ds, band):
            n+=1
            if err: errs.append({"qid":q,"mid":mid,"err":err})
            else: final[(q,mid)]=out
            if n%500==0: print(f"  ds {n}/{len(band)} ({time.time()-t0:.0f}s, err={len(errs)})", flush=True)
    scores={}
    for (q,mid,txt,nb) in items:
        mm=final.get((q,mid)) or m27[(q,mid)]
        scores.setdefault(q,{})[mid]=min(IRR.get(mm.get("store","none"),1.0), IRR.get(mm.get("world","none"),1.0))
    json.dump(scores, open(OUT/"scores_b2.json","w"))
    print(f"saved scores_b2.json ({sum(len(v) for v in scores.values())} items)", flush=True)
json.dump(errs, open(OUT/f"errors_{STAGE}.json","w"))
print(f"STAGE {STAGE} DONE, n_error={len(errs)}", flush=True)
