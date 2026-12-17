"""Bounded temp=0 blinded reference audit. No QA generation or old-result writes."""
from __future__ import annotations
import argparse
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/co_check_blind_audit_v1'
PREPARED=OUT/'prepared'
CONTRACT=ROOT/'paper_a/CO_CHECK_BLIND_AUDIT_CONTRACT_V1_2026-09-08.md'
CALIBRATION=OUT/'calibration_v1.json'
MODELS=('glm-5.2','MiniMax-M3')
CONFIG={'models':list(MODELS),'temperature':0,'max_completion_tokens':2048,
        'm3_extra_body':{'thinking':{'type':'disabled'}},'max_attempts_per_request':2,
        'max_total_attempts':224,'request_wall_seconds':90,'run_wall_seconds':1800,
        'parse':'standalone yes/no only','protocol':'co_check_blind_audit_v1'}


class AuditError(RuntimeError):pass
class IntegrityError(AuditError):pass


def sha(data:bytes)->str:return hashlib.sha256(data).hexdigest()
def canonical(obj)->str:return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def file_sha(path:Path)->str:return sha(path.read_bytes())
def utc()->str:return datetime.now(timezone.utc).isoformat()


def atomic_json(path:Path,obj)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w') as stream:
        stream.write(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
        stream.flush();os.fsync(stream.fileno())
    temp.replace(path)
    directory_fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(directory_fd)
    finally:os.close(directory_fd)


@contextmanager
def exclusive_run(output:Path):
    output.mkdir(parents=True,exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise IntegrityError('RUN_ALREADY_ACTIVE') from exc
        try:yield
        finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


def parse_verdict(content:str)->bool:
    if not isinstance(content,str) or content.strip().lower() not in {'yes','no'}:
        raise AuditError('INVALID_STANDALONE_VERDICT')
    return content.strip().lower()=='yes'


def validate_raw_response(model:str,response:dict)->None:
    requested={'model':model,'temperature':0,'max_completion_tokens':2048}
    if model=='MiniMax-M3':requested['extra_body']=CONFIG['m3_extra_body']
    if response.get('requested_config')!=requested:raise IntegrityError('RAW_REQUEST_CONFIG_DRIFT')
    try:
        choices=response['raw_response']['choices']
        if not isinstance(choices,list) or len(choices)!=1:raise AuditError('NON_SINGLE_COMPLETION')
        choice=choices[0];message=choice['message'];original=message['content']
    except (KeyError,TypeError,IndexError) as exc:raise IntegrityError('RAW_MESSAGE_MISSING') from exc
    if choice.get('finish_reason')!='stop':raise AuditError('INCOMPLETE_OR_NONSTANDARD_FINISH')
    if message.get('refusal') or message.get('tool_calls') or message.get('function_call'):
        raise AuditError('REFUSAL_OR_TOOL_RESPONSE')
    if response.get('status')!='RETURNED' or (original or '').strip()!=response.get('content'):
        raise IntegrityError('RAW_MESSAGE_CONTENT_DRIFT')


def official_prompt_function():
    source=(ROOT/'experiments/wp_common.py').read_text()
    fn=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='get_anscheck_prompt')
    env={'JudgeError':AuditError}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'official_answer_check','exec'),env)
    return env['get_anscheck_prompt']


def load_bundle()->tuple[list[dict],list[dict],dict]:
    manifest=json.loads((PREPARED/'manifest.json').read_text())
    for group in ('inputs','artifacts'):
        for item in manifest[group]:
            if file_sha(ROOT/item['path'])!=item['sha256']:
                raise IntegrityError(f"PREPARED_SOURCE_DRIFT: {item['path']}")
    if file_sha(CONTRACT)!=manifest['protocol_sha256']:
        raise IntegrityError('CONTRACT_DRIFT')
    packets=[json.loads(line) for line in (PREPARED/'blind_packets.jsonl').read_text().splitlines() if line]
    order=json.loads((PREPARED/'presentation_order.json').read_text())['audit_ids']
    by_id={r['audit_id']:r for r in packets}
    if len(by_id)!=len(packets) or set(order)!=set(by_id) or len(order)!=len(packets):
        raise IntegrityError('BLIND_ID_COVERAGE')
    if len(packets)!=manifest['n_selected'] or not 0<len(packets)<=48:
        raise IntegrityError('BLIND_SAMPLE_SIZE')
    for row in packets:
        if set(row)!={'audit_id','question','reference','hypothesis','official_prompt'}:
            raise IntegrityError('BLIND_FIELD_LEAK')
        if not 0<len(row['hypothesis'])<200:
            raise IntegrityError('INCOMPLETE_SAVED_HYPOTHESIS')
    prompt_fn=official_prompt_function()
    controls=json.loads(CALIBRATION.read_text())['fixtures']
    if len(controls)!=8 or len({r['audit_id'] for r in controls})!=8:
        raise IntegrityError('CALIBRATION_COVERAGE')
    calibration=[]
    for row in controls:
        if type(row['expected']) is not bool:raise IntegrityError('CALIBRATION_EXPECTED_TYPE')
        calibration.append({'audit_id':row['audit_id'],'expected':row['expected'],
          'official_prompt':prompt_fn(row['question_type'],row['question'],row['reference'],row['hypothesis'],False)})
    sources={str(p.relative_to(ROOT)):file_sha(p) for p in
             [PREPARED/'manifest.json',CONTRACT,CALIBRATION,Path(__file__),ROOT/'experiments/wp_common.py']}
    frozen={'config':CONFIG,'source_hashes':sources,'audit_ids':order,
            'calibration_prompts':{r['audit_id']:sha(r['official_prompt'].encode()) for r in calibration}}
    return [by_id[key] for key in order],calibration,frozen


def load_provider_context():
    # Only key-loading and endpoint functions; no tokenizer/client/API module initialization.
    tree=ast.parse((ROOT/'experiments/wp_common.py').read_text())
    functions=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in {'load_keys','endpoint_for'}]
    env={'Path':Path,'os':os,'re':re,'REPO':ROOT,'_KEYS':None}
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            if node.targets[0].id in {'MINIMAX_BASE','ARK_BASE'}:env[node.targets[0].id]=ast.literal_eval(node.value)
    exec(compile(ast.Module(body=functions,type_ignores=[]),'provider_key_functions','exec'),env)
    return env


def worker(payload_path:Path)->None:
    import httpx
    from openai import OpenAI
    payload=json.loads(payload_path.read_text())
    config=payload['config'];model=payload['model']
    if config!=CONFIG or model not in MODELS:raise IntegrityError('WORKER_CONFIG')
    env=load_provider_context();keys=env['load_keys']();base,keyname=env['endpoint_for'](model)
    requested={'model':model,'messages':[{'role':'user','content':payload['prompt']}],
               'temperature':0,'max_completion_tokens':2048}
    if model=='MiniMax-M3':requested['extra_body']=CONFIG['m3_extra_body']
    try:
        with httpx.Client(trust_env=False,timeout=75) as http:
            with OpenAI(base_url=base,api_key=keys[keyname],max_retries=0,timeout=75,http_client=http) as client:
                response=client.chat.completions.create(**requested)
                raw=response.model_dump(mode='json')
        content=(raw['choices'][0]['message']['content'] or '').strip()
        result={'status':'RETURNED','content':content,'raw_response':raw,
                'endpoint':base,'key_name':keyname,'requested_config':{k:v for k,v in requested.items() if k!='messages'}}
    except Exception as exc:
        message=str(exc)
        for secret in keys.values():
            if secret:message=message.replace(secret,'[REDACTED]')
        result={'status':'ERROR','error_type':type(exc).__name__,'error':message[:2000],
                'status_code':getattr(exc,'status_code',None)}
    atomic_json(Path(payload['response_path']),result)


def invoke_worker(model:str,prompt:str,response_path:Path,timeout:float)->dict:
    payload_path=response_path.with_suffix('.request.json')
    try:
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(payload_path)],
                              cwd=ROOT,capture_output=True,text=True,timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise AuditError('HARD_REQUEST_TIMEOUT') from exc
    if result.returncode!=0:raise AuditError(f'WORKER_PROCESS_EXIT_{result.returncode}')
    if not response_path.is_file():raise AuditError('MISSING_WORKER_RESPONSE')
    response=json.loads(response_path.read_text())
    if response.get('status')!='RETURNED':
        raise AuditError('PROVIDER_ERROR: '+response.get('error_type','Unknown')+': '+response.get('error',''))
    return response


class RunBudget:
    def __init__(self,started_at:str,attempts_dir:Path,rpm:int=20):
        self.deadline=datetime.fromisoformat(started_at).timestamp()+CONFIG['run_wall_seconds']
        old=[json.loads(p.read_text()) for p in attempts_dir.glob('*.json')]
        self.count=len(old);self.rpm=min(20,max(1,rpm));self.lock=threading.Lock()
        self.events=deque(sorted(datetime.fromisoformat(r['started_at']).timestamp() for r in old))

    def acquire(self)->float:
        while True:
            with self.lock:
                now=time.time()
                if now>=self.deadline:raise AuditError('RUN_WALL_LIMIT')
                if self.count>=224:raise AuditError('TOTAL_ATTEMPT_LIMIT')
                while self.events and self.events[0]<=now-60:self.events.popleft()
                if len(self.events)<self.rpm:
                    self.count+=1;self.events.append(now)
                    return min(90,self.deadline-now)
                delay=min(0.5,60-(now-self.events[0]))
            time.sleep(max(.01,delay))


def run_request(*,output:Path,model:str,case:dict,phase:str,fingerprint:str,budget,
                invoke=invoke_worker)->dict:
    identity={'model':model,'audit_id':case['audit_id'],'phase':phase,'fingerprint':fingerprint,
              'prompt_sha256':sha(case['official_prompt'].encode()),'config':CONFIG}
    cid=sha((model+'|'+case['audit_id']).encode())[:24]
    directory=output/'attempts';directory.mkdir(parents=True,exist_ok=True)
    def expected_payload(response_path):
        return {'model':model,'prompt':case['official_prompt'],'config':CONFIG,'response_path':str(response_path)}
    def check_payload(response_path):
        payload_path=response_path.with_suffix('.request.json')
        if not payload_path.is_file() or json.loads(payload_path.read_text())!=expected_payload(response_path):
            raise IntegrityError('SAVED_REQUEST_PAYLOAD_DRIFT')
    def successful_record(started,response_path,response,recovered=False):
        validate_raw_response(model,response)
        content=response.get('content')
        if model=='MiniMax-M3' and isinstance(content,str) and '<think>' in content.lower():
            raise AuditError('M3_THINKING_NOT_DISABLED')
        verdict=parse_verdict(content)
        record={**started,'status':'SUCCESS','finished_at':utc(),'verdict':verdict,'content':content,
                'content_sha256':sha(content.encode()),'response_path':str(response_path.relative_to(ROOT)),
                'response_sha256':file_sha(response_path),'usage':response.get('raw_response',{}).get('usage')}
        if recovered:record['recovered_from_started']=True
        return record
    previous=sorted(directory.glob(cid+'__*.json'))
    if len(previous)>2:raise IntegrityError('TOO_MANY_PRIOR_ATTEMPTS')
    for index,path in enumerate(previous,1):
        row=json.loads(path.read_text())
        if path.name!=f'{cid}__{index}.json' or row.get('attempt')!=index:
            raise IntegrityError('ATTEMPT_SEQUENCE')
        if any(row.get(k)!=value for k,value in identity.items()):raise IntegrityError('ATTEMPT_IDENTITY')
        if row['status'] not in {'STARTED','ERROR','SUCCESS'}:raise IntegrityError('ATTEMPT_STATUS')
        if row['status']=='ERROR':
            if row.get('retryable') is not True:raise AuditError('NON_RETRYABLE_PRIOR_ATTEMPT')
            rawpath=output/'raw'/f'{cid}__{index}.json'
            check_payload(rawpath)
            if row.get('response_path'):
                if row['response_path']!=str(rawpath.relative_to(ROOT)) or not rawpath.is_file() or file_sha(rawpath)!=row.get('response_sha256'):
                    raise IntegrityError('RAW_RESPONSE_DRIFT')
            elif rawpath.exists():raise IntegrityError('UNRECORDED_TERMINAL_RESPONSE')
        if row['status']=='STARTED':
            if index!=len(previous):raise IntegrityError('ATTEMPT_AFTER_UNKNOWN')
            rawpath=output/'raw'/f'{cid}__{index}.json'
            if not rawpath.is_file():
                # An orphaned worker may still be active. Do not launch a replacement.
                raise AuditError('UNKNOWN_PRIOR_ATTEMPT: no terminal raw response; no redispatch')
            check_payload(rawpath)
            raw=json.loads(rawpath.read_text())
            try:
                if raw.get('status')=='ERROR':raise AuditError('RECOVERED_PROVIDER_ERROR')
                recovered=successful_record(row,rawpath,raw,recovered=True)
            except IntegrityError:raise
            except AuditError as exc:
                atomic_json(path,{**row,'status':'ERROR','finished_at':utc(),'error_type':type(exc).__name__,
                                  'error':str(exc),'response_path':str(rawpath.relative_to(ROOT)),
                                  'response_sha256':file_sha(rawpath),'recovered_from_started':True,'retryable':True})
            else:
                atomic_json(path,recovered);return recovered
        if row['status']=='SUCCESS':
            if index!=len(previous):raise IntegrityError('ATTEMPT_AFTER_SUCCESS')
            rawpath=ROOT/row['response_path']
            check_payload(rawpath)
            if file_sha(rawpath)!=row['response_sha256']:raise IntegrityError('RAW_RESPONSE_DRIFT')
            raw=json.loads(rawpath.read_text())
            validate_raw_response(model,raw)
            if raw.get('status')!='RETURNED' or raw.get('content')!=row['content']:
                raise IntegrityError('RAW_CONTENT_DRIFT')
            if type(row.get('verdict')) is not bool or sha(row['content'].encode())!=row['content_sha256'] or parse_verdict(row['content'])!=row['verdict']:
                raise IntegrityError('CACHED_VERDICT_DRIFT')
            return row
    for attempt in range(len(previous)+1,3):
        timeout=budget.acquire()
        path=directory/f'{cid}__{attempt}.json'
        started={**identity,'attempt':attempt,'status':'STARTED','started_at':utc()}
        atomic_json(path,started) # counts an unknown request even if the parent dies at the next step
        response_path=output/'raw'/f'{cid}__{attempt}.json'
        response_path.parent.mkdir(parents=True,exist_ok=True)
        try:
            atomic_json(response_path.with_suffix('.request.json'),expected_payload(response_path))
            response=invoke(model,case['official_prompt'],response_path,timeout)
            if not response_path.is_file():raise IntegrityError('RAW_RESPONSE_NOT_SAVED')
            saved=json.loads(response_path.read_text())
            if saved!=response:raise IntegrityError('RETURNED_SAVED_RESPONSE_DRIFT')
            record=successful_record(started,response_path,saved)
        except Exception as exc:
            record={**started,'status':'ERROR','finished_at':utc(),'error_type':type(exc).__name__,'error':str(exc)[:2000],
                    'retryable':isinstance(exc,AuditError) and not isinstance(exc,IntegrityError)}
            if response_path.exists():record.update(response_path=str(response_path.relative_to(ROOT)),response_sha256=file_sha(response_path))
            atomic_json(path,record)
            if isinstance(exc,IntegrityError) or not isinstance(exc,AuditError):raise
            continue
        atomic_json(path,record)
        return record
    raise AuditError(f'RETRY_EXHAUSTED: {model}/{case["audit_id"]}')


def run_phase(cases:list[dict],phase:str,request,concurrency:int=2)->tuple[list[dict],dict|None]:
    completed=[]
    with ThreadPoolExecutor(max_workers=min(2,max(1,concurrency))) as pool:
        for case in cases:
            pending={model:pool.submit(request,model,case,phase) for model in MODELS}
            failures=[]
            for model,future in pending.items():
                try:row=future.result();completed.append(row)
                except Exception as exc:
                    failures.append({'audit_id':case['audit_id'],'model':model,'phase':phase,
                                     'error_type':type(exc).__name__,'error':str(exc)[:2000]})
            if failures:return completed,{'kind':'TECHNICAL_STOP','errors':failures}
            if phase=='calibration':
                wrong=[r for r in completed[-2:] if r['verdict']!=case['expected']]
                if wrong:return completed,{'kind':'CALIBRATION_FAIL','audit_id':case['audit_id'],
                                           'models':[r['model'] for r in wrong],'expected':case['expected']}
            print(f'{phase}: {len(completed)//2}/{len(cases)} cases completed',flush=True)
    return completed,None


def main(args)->None:
    if args.start<0 or (args.limit is not None and args.limit<1):raise AuditError('INVALID_SLICE')
    if not 1<=args.api_max_rpm<=20 or not 1<=args.api_concurrency<=2:raise AuditError('INVALID_REQUEST_LIMITS')
    packets,controls,frozen=load_bundle();fingerprint=sha(canonical(frozen).encode())
    chosen=packets[args.start:None if args.limit is None else args.start+args.limit]
    if args.question_id:chosen=[p for p in chosen if p['audit_id'] in set(args.question_id)]
    if args.dry_run or not args.run:
        print(json.dumps({'status':'DRY_RUN','model_calls':0,'fingerprint':fingerprint,'selected_cases':len(chosen),
              'frozen_sample_size':len(packets),'calibration_controls':len(controls),'config':CONFIG},indent=2));return
    if not chosen and not args.calibration_only:raise AuditError('EMPTY_REQUESTED_SLICE')
    OUT.mkdir(exist_ok=True);run_path=OUT/'run_manifest.json'
    if run_path.exists():
        if not args.resume:raise IntegrityError('EXISTING_RUN_REQUIRES_EXACT_RESUME')
        run=json.loads(run_path.read_text())
        if run.get('fingerprint')!=fingerprint or run.get('frozen')!=frozen:raise IntegrityError('RUN_FINGERPRINT_DRIFT')
        if run['api_max_rpm']!=args.api_max_rpm or run['api_concurrency']!=args.api_concurrency:
            raise IntegrityError('RUN_TRANSPORT_CONFIG_DRIFT')
        if (OUT/'status.json').exists():
            prior=json.loads((OUT/'status.json').read_text())
            if prior['status'].startswith('STOPPED'):raise AuditError('FROZEN_STOP_RULE_ALREADY_REACHED')
    else:
        run={'fingerprint':fingerprint,'frozen':frozen,'started_at':utc(),
             'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
             'python':sys.version,'api_max_rpm':min(20,args.api_max_rpm),'api_concurrency':min(2,args.api_concurrency)}
        atomic_json(run_path,run)
    budget=RunBudget(run['started_at'],OUT/'attempts',args.api_max_rpm)
    def request(model,case,phase):return run_request(output=OUT,model=model,case=case,phase=phase,fingerprint=fingerprint,budget=budget)
    calibration,stop=run_phase(controls,'calibration',request,args.api_concurrency)
    status={'fingerprint':fingerprint,'updated_at':utc(),'n_calibration_success':len(calibration),
            'n_calibration_expected':16,'n_benchmark_expected':2*len(packets),'stop':stop,
            'sample_size':len(packets),'interpretation':'New reference-based audit; never replaces old scores or validates B2.'}
    benchmark=[]
    if stop:status['status']='STOPPED_'+stop['kind']
    elif args.calibration_only:status['status']='CALIBRATION_PASS'
    else:
        benchmark,stop=run_phase(chosen,'benchmark',request,args.api_concurrency)
        status['stop']=stop
        status['status']='STOPPED_'+stop['kind'] if stop else 'COMPLETE' if len(chosen)==len(packets) else 'PARTIAL_SLICE'
    attempts=[json.loads(p.read_text()) for p in sorted((OUT/'attempts').glob('*.json'))]
    successful=[r for r in attempts if r['status']=='SUCCESS']
    successful_keys={(r['model'],r['audit_id']) for r in successful}
    errors=[r for r in attempts if r['status']!='SUCCESS']
    (OUT/'errors.jsonl').write_text(''.join(canonical({**r,'recovered':(r['model'],r['audit_id']) in successful_keys})+'\n' for r in errors))
    status.update(updated_at=utc(),n_attempts=len(attempts),n_error_attempts=len(errors),
                  n_unresolved_requests=len(({(r['model'],r['audit_id']) for r in errors} |
                       {(r['model'],r['audit_id']) for r in (status.get('stop') or {}).get('errors',[])})-successful_keys),
                  n_benchmark_success=sum(r['phase']=='benchmark' for r in successful))
    atomic_json(OUT/'status.json',status)
    print(json.dumps(status,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--run',action='store_true');parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--calibration-only',action='store_true')
    parser.add_argument('--start',type=int,default=0);parser.add_argument('--limit',type=int)
    parser.add_argument('--question-id',action='append',help='Opaque audit_id only, never the original qid')
    parser.add_argument('--api-max-rpm',type=int,default=20);parser.add_argument('--api-concurrency',type=int,default=2)
    args=parser.parse_args()
    if args.worker:worker(args.worker)
    elif args.run and not args.dry_run:
        with exclusive_run(OUT):main(args)
    else:main(args)
