"""Protocol controls and transport/resume tests; no paid model calls."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'understanding_csv/scripts'))
import score_prompt_pilot as scoring
import run_model as runner
from codex_tool_policy import audit_tool_events

def response(case,value,status='ok'):
    key=scoring.answer_key(case)
    if key=='notes' and isinstance(value,list):
        value=[{k:n[k] for k in ('pitch_midi','start_s','end_s','voice')} for n in value]
    return {'model':'control','representation':'text','prompt_style':'transform','case_id':case.get('case_id',case.get('id')),
            'status':status,'finish_reason':'stop','answer_text':json.dumps({key:value})}

class FixedProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=[json.loads(x) for x in (ROOT/'understanding_csv/dataset/cases.jsonl').read_text().splitlines() if x.strip()]
    def score(self,task,answer):
        cases=[c for c in self.cases if c['task']==task]
        rows=[answer(c) for c in cases]
        return scoring.score_results(cases,rows)[1]['groups'][0]['tasks'][task]
    def test_reference_failure_and_hf_adapter_for_every_task(self):
        for task in scoring.TASK_COUNTS:
            cases=[{**c,'id':c['case_id']} for c in self.cases if c['task']==task]
            for c in cases:del c['case_id']
            rows=[response(c,c['gt'][scoring.answer_key(c)]) for c in cases]
            _,summary=scoring.score_results(cases,rows);entry=summary['groups'][0]['tasks'][task]
            self.assertTrue(entry['complete'],task);self.assertAlmostEqual(entry['task_score'],100,msg=task)
            failed=[response(c,None,'error') for c in cases]
            _,summary=scoring.score_results(cases,failed)
            self.assertEqual(summary['groups'][0]['tasks'][task]['task_score'],0,task)
            _,partial=scoring.score_results(cases,rows[:-1]);entry=partial['groups'][0]['tasks'][task]
            self.assertFalse(entry['complete']);self.assertIsNone(entry['task_score'])
    def test_pairing_and_balancing(self):
        qa=self.score('speech_qa',lambda c:response(c,'A'))
        self.assertEqual(qa['task_score'],0);self.assertEqual(qa['metrics']['individual']['accuracy'],.5)
        ec=self.score('event_classification',lambda c:response(c,'Clapping'))
        self.assertAlmostEqual(ec['task_score'],10)
    def test_scene_three_equal_groups(self):
        def answer(c):
            val='wrong' if c['stratum']=='one_word' else c['gt'][scoring.answer_key(c)]
            return response(c,val)
        result=self.score('audio_qa',answer)
        self.assertAlmostEqual(result['task_score'],200/3)
        self.assertEqual({k:v['count'] for k,v in result['metrics']['by_question_type'].items()},
                         {'yes_no':27,'one_word':16,'spoken_mcq':7})
    def test_timing_matching_and_voice(self):
        refs=[{'class':'Dog','start_s':0.,'end_s':1.}]*2
        self.assertEqual(scoring.temporal_counts(refs,refs[:1],'class',.2,.2),{'tp':1,'fp':0,'fn':1})
        self.assertTrue(scoring.sed_score([],[],True)['exact'])
        self.assertFalse(scoring.sed_score([],[],False)['exact'])
        result=self.score('music_transcription',lambda c:response(c,[{**n,'voice':'other'} for n in c['gt']['notes']]))
        self.assertEqual(result['task_score'],100)

class Transport(unittest.TestCase):
    def job(self):
        return {'case_id':'example','task':'asr','model':'test-model','representation':'text','prompt_style':'transform',
          'prompt_version':'understanding_v2_transform','representation_version':'test','system_text':'system','user_text':'spectrum'}
    def config(self):
        return {'provider':'chat','endpoint':'https://example.invalid/v1/chat/completions','returned_model':'test-model',
          'max_tokens':65536,'token_limit_field':'max_tokens','reasoning_effort':'high','image_detail':'high',
          'timeout':1,'queue_timeout':1,'attempts':2}
    def data(self):
        return {'model':'test-model','choices':[{'finish_reason':'stop','message':{'content':'{"text":"hi"}'}}]}
    def test_truncation_model_and_tool_checks(self):
        data=self.data();self.assertEqual(runner.classify_reply(data,self.job(),self.config())['status'],'ok')
        data['choices'][0]['finish_reason']='length'
        self.assertEqual(runner.classify_reply(data,self.job(),self.config())['error_type'],'finish_length')
        data=self.data();data['model']='wrong'
        self.assertEqual(runner.classify_reply(data,self.job(),self.config())['error_type'],'model_mismatch')
        data=self.data();data['choices'][0]['message']['tool_calls']=[{'name':'search'}]
        self.assertEqual(runner.classify_reply(data,self.job(),self.config())['error_type'],'tool_or_refusal')
    def test_resume_and_no_quality_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            row={'status':'error','error_type':'finish_length','answer_text':'partial','finish_reason':'length'}
            with patch.object(runner,'chat',return_value=row) as call:
                first=runner.run_one(self.job(),self.config(),Path(temp),'secret')
                second=runner.run_one(self.job(),self.config(),Path(temp),'secret')
                self.assertEqual(call.call_count,1);self.assertEqual(first,second)
                changed={**self.config(),'max_tokens':123}
                with self.assertRaises(ValueError):runner.run_one(self.job(),changed,Path(temp),'secret')
    def test_transport_retry_and_secret_redaction(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(runner,'chat',side_effect=[runner.requests.ConnectionError('secret failed'),{'status':'ok','answer_text':'{}'}]) as call,patch.object(runner.time,'sleep'):
                row=runner.run_one(self.job(),self.config(),Path(temp),'secret')
                self.assertEqual(row['attempts'],2);self.assertEqual(call.call_count,2)
                for f in Path(temp).rglob('*.json'):self.assertNotIn('secret',f.read_text())
    def test_ferry_queue_strip(self):
        raw='TRAE 排队中：第 200 位（模型繁忙）\nTRAE 排队结束，开始回答\n{"class":"Cough"}'
        self.assertEqual(runner.strip_ferry_queue(raw),'{"class":"Cough"}')
    def test_http_payload_and_stream_transport(self):
        class Reply:
            status_code=200
            text=json.dumps({'model':'test-model','choices':[{'finish_reason':'stop','message':{'content':'{"text":"ok"}'}}]})
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def iter_lines(self):
                for content,finish in [('TRAE 排队中：第 2 位\n',None),('TRAE 排队结束，开始回答\n{"text":"ok"}','stop')]:
                    yield b'data: '+json.dumps({'model':'test-model','choices':[{'delta':{'content':content},'finish_reason':finish}]}).encode()
                yield b'data: [DONE]'
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(runner.requests,'post',return_value=Reply()) as post:
                row=runner.chat(self.job(),self.config(),Path(temp),'secret')
                self.assertEqual(row['status'],'ok')
                self.assertEqual(post.call_args.kwargs['json']['max_tokens'],65536)
                self.assertEqual(post.call_args.kwargs['json']['messages'][1]['content'],'spectrum')
                self.assertFalse(post.call_args.kwargs['allow_redirects'])
                cfg={**self.config(),'provider':'ferry'}
                row=runner.chat(self.job(),cfg,Path(temp),'ferry')
                self.assertEqual(row['answer_text'],'{"text":"ok"}')
                first=(Path(temp)/'events.sse').read_text().splitlines()[0]
                self.assertIn('排队中',json.loads(first[6:])['choices'][0]['delta']['content'])
    def test_image_checksum_and_unverified_codex_log(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);image=p/'input.png';image.write_bytes(b'\x89PNG\r\n\x1a\nfixture')
            job={**self.job(),'representation':'image','image_path':str(image),'image_sha256':runner.sha(image.read_bytes())}
            body=runner.payload(job,self.config());self.assertEqual(body['messages'][1]['content'][1]['image_url']['detail'],'high')
            image.write_bytes(b'changed')
            with self.assertRaises(ValueError):runner.payload(job,self.config())
            events=p/'attempts/001/events.jsonl';events.parent.mkdir(parents=True);events.write_text('not JSON\n')
            self.assertFalse(runner.audit_codex_attempts(p)['accepted'])
    def test_empty_resource_allowance_and_negative(self):
        item={'id':'x','type':'mcp_tool_call','server':'codex','tool':'list_mcp_resources','arguments':{},'status':'completed',
          'error':None,'result':{'structured_content':None,'content':[{'type':'text','text':'{"resources":[]}'}]}}
        self.assertTrue(audit_tool_events([item])['accepted'])
        item['result']['content'][0]['text']='{"resources":[{"text":"answer"}]}'
        self.assertFalse(audit_tool_events([item])['accepted'])
        self.assertFalse(audit_tool_events([{'id':'x','type':'command_execution','status':'completed'}])['accepted'])

if __name__=='__main__':unittest.main()
