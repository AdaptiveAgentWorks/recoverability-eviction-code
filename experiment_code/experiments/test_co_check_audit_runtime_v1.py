"""Offline tests for strict judging, exact resume and substantive-failure stop."""
import ast
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]


def legacy_parser():
    tree=ast.parse((ROOT/'experiments/wp_common.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='parse_judge_label')
    env={'re':re,'JudgeError':ValueError}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'legacy_parser','exec'),env)
    return env['parse_judge_label']


class LegacyFailure(unittest.TestCase):
    def test_non_standalone_yes_or_no_is_not_a_verdict(self):
        with self.assertRaises(ValueError):
            legacy_parser()('The answer could be yes or no.')


spec=importlib.util.spec_from_file_location('audit_runtime',ROOT/'experiments/run_co_check_blind_audit_v1.py')
rt=importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


class Budget:
    def __init__(self):self.count=0
    def acquire(self):self.count+=1;return 90


def response(model,content):
    requested={'model':model,'temperature':0,'max_completion_tokens':2048}
    if model=='MiniMax-M3':requested['extra_body']=rt.CONFIG['m3_extra_body']
    return {'status':'RETURNED','content':content,'requested_config':requested,
            'raw_response':{'model':model,'choices':[{'finish_reason':'stop','message':{'content':content}}],'usage':{'total_tokens':4}}}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'tmp')
        self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name);self.budget=Budget()
        self.case={'audit_id':'opaque01','official_prompt':'Frozen official prompt'}
        self.calls=[]

    def invoke(self,contents):
        iterator=iter(contents)
        def call(model,prompt,path,timeout):
            started=[json.loads(p.read_text()) for p in (self.out/'attempts').glob('*.json')]
            self.assertTrue(any(r['status']=='STARTED' and r['prompt_sha256']==rt.sha(prompt.encode()) for r in started))
            self.calls.append((model,prompt,timeout))
            value=next(iterator)
            if isinstance(value,Exception):raise value
            raw=response(model,value)
            rt.atomic_json(path,raw)
            return raw
        return call

    def request(self,invoke,**overrides):
        args=dict(output=self.out,model='MiniMax-M3',case=self.case,phase='benchmark',fingerprint='frozen',budget=self.budget,invoke=invoke)
        args.update(overrides)
        return rt.run_request(**args)

    def test_strict_parser(self):
        for text,expected in [('yes',True),(' NO\n',False),('Yes',True)]:
            self.assertIs(rt.parse_verdict(text),expected)
        for text in ['',None,True,'yes or no','The answer is yes.','"yes"','<think>x</think>yes','yesterday']:
            with self.subTest(text=text),self.assertRaises(rt.AuditError):rt.parse_verdict(text)

    def test_started_persisted_and_exact_success_resumed_without_dispatch(self):
        first=self.request(self.invoke(['yes']))
        again=self.request(self.invoke([]))
        self.assertEqual(first,again);self.assertEqual(len(self.calls),1);self.assertEqual(self.budget.count,1)

    def test_substantive_no_not_retried(self):
        row=self.request(self.invoke(['no','yes']))
        self.assertIs(row['verdict'],False);self.assertEqual(len(self.calls),1)

    def test_parse_error_exact_retry_and_resumes_without_third_attempt(self):
        row=self.request(self.invoke(['yes or no','yes']))
        self.assertIs(row['verdict'],True);self.assertEqual(len(self.calls),2)
        self.assertEqual(self.calls[0][:2],self.calls[1][:2])
        records=[json.loads(p.read_text()) for p in sorted((self.out/'attempts').glob('*.json'))]
        self.assertEqual([r['status'] for r in records],['ERROR','SUCCESS'])
        self.request(self.invoke([]));self.assertEqual(len(self.calls),2)

    def test_two_technical_errors_exhaust_resume_budget(self):
        with self.assertRaisesRegex(rt.AuditError,'RETRY_EXHAUSTED'):
            self.request(self.invoke([rt.AuditError('HARD_REQUEST_TIMEOUT'),'']))
        with self.assertRaisesRegex(rt.AuditError,'RETRY_EXHAUSTED'):self.request(self.invoke([]))
        self.assertEqual(len(self.calls),2)

    def test_unknown_started_attempt_stops_without_redispatch(self):
        def crash(*args):raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.request(crash)
        first=json.loads(next((self.out/'attempts').glob('*.json')).read_text())
        self.assertEqual(first['status'],'STARTED')
        with self.assertRaisesRegex(rt.AuditError,'UNKNOWN_PRIOR_ATTEMPT'):
            self.request(self.invoke(['no']))
        self.assertEqual(self.budget.count,1);self.assertEqual(len(self.calls),0)

    def test_crash_after_raw_response_recovers_verdict_without_redispatch(self):
        def crash(model,prompt,path,timeout):
            rt.atomic_json(path,response(model,'no'));raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.request(crash)
        row=self.request(self.invoke([]))
        self.assertIs(row['verdict'],False);self.assertTrue(row['recovered_from_started'])
        self.assertEqual(self.budget.count,1);self.assertEqual(len(self.calls),0)

    def test_crash_after_invalid_raw_can_use_exact_technical_retry(self):
        def crash(model,prompt,path,timeout):
            rt.atomic_json(path,response(model,'yes or no'));raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.request(crash)
        row=self.request(self.invoke(['yes']))
        self.assertEqual(row['attempt'],2);self.assertEqual(len(self.calls),1)

    def test_fingerprint_change_refused_before_dispatch(self):
        self.request(self.invoke(['yes']))
        with self.assertRaisesRegex(rt.IntegrityError,'ATTEMPT_IDENTITY'):
            self.request(self.invoke([]),fingerprint='different')

    def test_raw_file_tamper_refused(self):
        row=self.request(self.invoke(['yes']))
        rt.atomic_json(ROOT/row['response_path'],response('MiniMax-M3','no'))
        with self.assertRaisesRegex(rt.IntegrityError,'RAW_RESPONSE_DRIFT'):self.request(self.invoke([]))

    def test_verdict_requires_boolean_type_on_resume(self):
        self.request(self.invoke(['yes']))
        path=next((self.out/'attempts').glob('*.json'));row=json.loads(path.read_text());row['verdict']=1
        rt.atomic_json(path,row)
        with self.assertRaises(rt.IntegrityError):self.request(self.invoke([]))

    def test_returned_content_cannot_differ_from_saved_raw(self):
        def inconsistent(model,prompt,path,timeout):
            rt.atomic_json(path,response(model,'no'));return response(model,'yes')
        with self.assertRaises(rt.IntegrityError):self.request(inconsistent)

    def test_raw_provider_content_cannot_differ_from_derived_content(self):
        def inconsistent(model,prompt,path,timeout):
            row=response(model,'yes');row['raw_response']['choices'][0]['message']['content']='no'
            rt.atomic_json(path,row);return row
        with self.assertRaises(rt.IntegrityError):self.request(inconsistent)

    def test_request_config_drift_refused(self):
        def wrong_config(model,prompt,path,timeout):
            row=response(model,'yes');row['requested_config']['temperature']=.3
            rt.atomic_json(path,row);return row
        with self.assertRaises(rt.IntegrityError):self.request(wrong_config)

    def test_incomplete_refusal_or_tool_response_not_a_verdict(self):
        variants=[]
        for finish in ['length','content_filter',None]:
            row=response('MiniMax-M3','yes');row['raw_response']['choices'][0]['finish_reason']=finish;variants.append(row)
        for key,value in [('refusal','Cannot comply'),('tool_calls',[{'id':'call01'}])]:
            row=response('MiniMax-M3','yes');row['raw_response']['choices'][0]['message'][key]=value;variants.append(row)
        row=response('MiniMax-M3','yes');row['raw_response']['choices']*=2;variants.append(row)
        for row in variants:
            with self.subTest(raw=row),self.assertRaises(rt.AuditError):rt.validate_raw_response('MiniMax-M3',row)

    def test_programming_error_is_not_retried(self):
        with self.assertRaises(TypeError):self.request(self.invoke([TypeError('bug'),'yes']))
        self.assertEqual(len(self.calls),1)
        with self.assertRaisesRegex(rt.AuditError,'NON_RETRYABLE_PRIOR_ATTEMPT'):self.request(self.invoke(['yes']))
        self.assertEqual(len(self.calls),1)

    def test_prior_technical_response_tamper_refuses_retry(self):
        class OneBudget:
            count=0
            def acquire(self):
                self.count+=1
                if self.count>1:raise rt.AuditError('TEST_INTERRUPT_BEFORE_RETRY')
                return 90
        with self.assertRaisesRegex(rt.AuditError,'TEST_INTERRUPT_BEFORE_RETRY'):
            self.request(self.invoke(['yes or no']),budget=OneBudget())
        row=json.loads(next((self.out/'attempts').glob('*.json')).read_text())
        rt.atomic_json(ROOT/row['response_path'],response('MiniMax-M3','yes'))
        with self.assertRaisesRegex(rt.IntegrityError,'RAW_RESPONSE_DRIFT'):self.request(self.invoke(['yes']))
        self.assertEqual(len(self.calls),1)

    def test_sequence_gap_refused(self):
        self.request(self.invoke(['yes']))
        path=next((self.out/'attempts').glob('*.json'));path.rename(path.with_name(path.name.replace('__1','__2')))
        with self.assertRaisesRegex(rt.IntegrityError,'ATTEMPT_SEQUENCE'):self.request(self.invoke([]))

    def test_calibration_failure_stops_future_cases(self):
        calls=[]
        def request(model,case,phase):
            calls.append((model,case['audit_id'],phase))
            return {'model':model,'verdict':model!='MiniMax-M3'}
        _,stop=rt.run_phase([dict(self.case,expected=True),{'audit_id':'never','expected':True}],'calibration',request)
        self.assertEqual(stop['kind'],'CALIBRATION_FAIL');self.assertEqual(len(calls),2)
        self.assertTrue(all(c[1]=='opaque01' for c in calls))

    def test_benchmark_disagreement_does_not_retry_or_stop(self):
        calls=[]
        def request(model,case,phase):
            calls.append((model,case['audit_id']));return {'model':model,'verdict':model=='MiniMax-M3'}
        completed,stop=rt.run_phase([self.case,dict(self.case,audit_id='opaque02')],'benchmark',request)
        self.assertIsNone(stop);self.assertEqual(len(completed),4);self.assertEqual(len(calls),4)

    def test_wall_and_total_caps_before_dispatch(self):
        attempts=self.out/'attempts';attempts.mkdir()
        budget=rt.RunBudget(datetime.fromtimestamp(0,timezone.utc).isoformat(),attempts)
        with self.assertRaisesRegex(rt.AuditError,'RUN_WALL_LIMIT'):budget.acquire()
        budget=rt.RunBudget(rt.utc(),attempts);budget.count=224
        with self.assertRaisesRegex(rt.AuditError,'TOTAL_ATTEMPT_LIMIT'):budget.acquire()

    def test_exclusive_run_lock(self):
        with rt.exclusive_run(self.out):
            with self.assertRaisesRegex(rt.IntegrityError,'RUN_ALREADY_ACTIVE'):
                with rt.exclusive_run(self.out):pass


if __name__=='__main__':
    import sys
    if '--legacy-red' in sys.argv:
        unittest.main(argv=[sys.argv[0]],defaultTest='LegacyFailure')
    else:
        unittest.main(argv=[sys.argv[0]],defaultTest='RuntimeTests')
