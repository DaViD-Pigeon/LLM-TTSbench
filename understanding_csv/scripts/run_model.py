"""Run prepared understanding requests with Chat Completions, Ferry or Codex."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlsplit

import requests
from build_model_requests import read_jsonl
from codex_tool_policy import POLICY, audit_tool_events, is_tool

def encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def sha(value):return hashlib.sha256(value).hexdigest()

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(encode(value)+b'\n');tmp.replace(path)

def now():return datetime.now(timezone.utc).isoformat()

def canonical(model,provider):
    return model.replace('claude-','ferry-',1).removesuffix('[1m]') if provider=='ferry' else model

def payload(job,config):
    content=job['user_text']
    if job['representation']=='image':
        image=Path(job['image_path']).read_bytes()
        if sha(image)!=job['image_sha256']:raise ValueError('PNG changed after request preparation')
        image_url={'url':'data:image/png;base64,'+base64.b64encode(image).decode('ascii')}
        if config['image_detail']!='default':image_url['detail']=config['image_detail']
        content=[{'type':'text','text':content},{'type':'image_url','image_url':image_url}]
    result={'model':job['model'],'messages':[{'role':'system','content':job['system_text']},{'role':'user','content':content}],
      config['token_limit_field']:config['max_tokens'],'stream':config['provider']=='ferry'}
    if config['reasoning_effort']!='omit':result['reasoning_effort']=config['reasoning_effort']
    return result

def strip_ferry_queue(text):
    pattern=r'^(?:(?:TRAE\s*)?排队中[：:]第\s*\d+\s*位[^\n]*|(?:TRAE\s*)?排队结束，开始回答)\s*'
    while re.match(pattern,text):text=re.sub(pattern,'',text,count=1).lstrip()
    return text

def classify_reply(data,job,config):
    choice=(data.get('choices') or [{}])[0];msg=choice.get('message') or {}
    answer=msg.get('content');model=data.get('model');finish=choice.get('finish_reason')
    error=None
    if data.get('error'):error='provider_error'
    elif canonical(model or '',config['provider'])!=canonical(config['returned_model'],config['provider']):error='model_mismatch'
    elif finish!='stop':error='finish_'+str(finish)
    elif msg.get('tool_calls') or msg.get('function_call') or msg.get('refusal'):error='tool_or_refusal'
    elif not isinstance(answer,str) or not answer.strip():error='empty_answer'
    return {'status':'error' if error else 'ok','error_type':error,'answer_text':answer,
      'gateway_model':model,'finish_reason':finish,'usage':data.get('usage'),'request_id':data.get('id')}

def chat(job,config,dest,key):
    body=payload(job,config);save(dest/'request.json',body)
    headers={'Content-Type':'application/json'}
    if key:headers['Authorization']='Bearer '+key
    def safe(s):return s.replace(key,'[REDACTED]') if key and key!='ferry' else s
    stream=config['provider']=='ferry'
    with requests.post(config['endpoint'],json=body,headers=headers,stream=stream,
          timeout=(15,config['timeout']),allow_redirects=False) as response:
        if response.status_code!=200:
            (dest/'response.txt').write_text(safe(response.text))
            if response.status_code in (408,429) or response.status_code>=500:response.raise_for_status()
            return {'status':'error','error_type':'http_'+str(response.status_code),'http_status':response.status_code,
              'answer_text':None,'finish_reason':None,'gateway_model':None,'usage':None}
        if stream:
            chunks=[];model=finish=usage=rid=None;tool_events=[];refusal=None;start=time.monotonic()
            with (dest/'events.sse').open('w') as output:
                for line in response.iter_lines():
                    output.write(safe(line.decode(errors='replace'))+'\n');output.flush()
                    if time.monotonic()-start>config['queue_timeout']:raise TimeoutError('Ferry queue/request deadline exceeded')
                    if not line.startswith(b'data:'):continue
                    raw=line[5:].strip()
                    if raw==b'[DONE]':break
                    try:event=json.loads(raw)
                    except ValueError:raise RuntimeError('Invalid SSE response') from None
                    if event.get('error'):raise RuntimeError('Ferry provider returned an error; see redacted events.sse')
                    model=event.get('model') or model;usage=event.get('usage') or usage;rid=event.get('id') or rid
                    for c in event.get('choices',[]):
                        delta=c.get('delta',{});text=delta.get('content')
                        if isinstance(text,str):chunks.append(text)
                        if delta.get('tool_calls') or delta.get('function_call'):tool_events.append(delta)
                        refusal=delta.get('refusal') or refusal;finish=c.get('finish_reason') or finish
            if model is None or finish is None:raise RuntimeError('Ferry stream incomplete')
            answer=strip_ferry_queue(''.join(chunks).strip())
            data={'model':model,'usage':usage,'id':rid,'choices':[{'finish_reason':finish,
              'message':{'content':answer,'tool_calls':tool_events,'refusal':refusal}}]}
        else:
            raw=safe(response.text);(dest/'response.txt').write_text(raw)
            try:data=json.loads(raw)
            except ValueError:return {'status':'error','error_type':'invalid_response','answer_text':None,'finish_reason':None}
            if not isinstance(data,dict):return {'status':'error','error_type':'invalid_response','answer_text':None,'finish_reason':None}
        return {**classify_reply(data,job,config),'http_status':200}

def audit_codex_attempts(directory):
    audits=[];counts=Counter();logs=[];malformed=False
    for path in sorted(directory.glob('attempts/*/events.jsonl')):
        tools=[]
        for line in path.read_text().splitlines():
            if not line.strip():continue
            try:event=json.loads(line)
            except ValueError:malformed=True;continue
            if event.get('type') in ('item.started','item.completed') and is_tool(event.get('item',{})):tools.append(event['item'])
        a=audit_tool_events(tools);audits.append(a);counts.update(a['completed_call_counts'])
        logs.append({'path':str(path.relative_to(directory)),'sha256':sha(path.read_bytes())})
    accepted=bool(audits) and not malformed and all(a['accepted'] for a in audits)
    return {'policy':POLICY,'accepted':accepted,'category':'external_or_unverified_tools' if not accepted else 'empty_resource_queries_only' if counts else 'no_tools',
      'strict_zero_tool':accepted and not counts,'completed_call_counts':dict(counts),'raw_logs':logs}

def run_one(job,config,directory,key):
    target=directory/'cases'/sha(job['case_id'].encode())[:24];target.mkdir(parents=True,exist_ok=True)
    digest=sha(encode({'job':job,'config':config}));receipt=target/'response.json'
    with (target/'case.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            prior=json.loads(receipt.read_text())
            if prior['request_digest']!=digest:raise ValueError('Existing result has a different request/configuration')
            return prior
        save(target/'job.json',job);started=time.monotonic()
        row={k:job[k] for k in ('case_id','task','model','representation','prompt_style','prompt_version','representation_version')}
        row.update(provider=config['provider'],request_digest=digest)
        # Never overwrite raw interrupted attempts, and do not discard their
        # tool audit when a Codex transport attempt needs to resume.
        prior_attempts=sorted((target/'attempts').glob('[0-9]*'))
        first=max((int(p.name) for p in prior_attempts),default=0)+1
        for number in range(first,first+config['attempts']):
            dest=target/'attempts'/f'{number:03d}';dest.mkdir(parents=True,exist_ok=False)
            try:
                if config['provider']=='codex':
                    from codex_client import codex
                    result=codex({**job,'requested_model':job['model'],'reasoning_effort':config['reasoning_effort'],
                      'output_token_limit':config['max_tokens'],'timeout':config['timeout']},dest)
                else:result=chat(job,config,dest,key)
                row.update(result);break
            except (requests.RequestException,RuntimeError,TimeoutError,subprocess.TimeoutExpired) as error:
                message=str(error)
                if key and key!='ferry':message=message.replace(key,'[REDACTED]')
                save(dest/'transport-error.json',{'type':type(error).__name__,'message':message[:1000]})
                row.update(status='error',error_type=type(error).__name__,answer_text=None,finish_reason=None,usage=None)
                if number<first+config['attempts']-1:time.sleep(min(60,10*2**(number-first)))
        row.update(attempts=number,completed_utc=now(),elapsed_s=round(time.monotonic()-started,2))
        if config['provider']=='codex':
            row['tool_audit']=audit_codex_attempts(target)
            if not row['tool_audit']['accepted']:row.update(status='error',error_type='tool_use')
        save(receipt,row);return row

def execute(args):
    provider=args.provider
    endpoint=args.base_url
    if provider=='ferry' and not endpoint:endpoint='http://127.0.0.1:8790/v1'
    if provider!='codex':
        if not endpoint:raise ValueError('--base-url is required for Chat Completions')
        parsed=urlsplit(endpoint)
        if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('Use an HTTP(S) base URL without credentials, query or fragment')
        endpoint=endpoint.rstrip('/')
        if not endpoint.endswith('/chat/completions'):endpoint+='/chat/completions'
    elif endpoint:raise ValueError('Codex uses the existing ChatGPT login, not --base-url')
    if provider=='codex' and args.reasoning_effort=='omit':raise ValueError('Codex requires an explicit reasoning effort')
    key=os.environ.get(args.api_key_env,'')
    if provider=='ferry' and not key:key='ferry'
    if provider=='chat' and not key:raise ValueError('Set '+args.api_key_env+' in the environment')
    config={'provider':provider,'endpoint':endpoint,'model':args.model,'returned_model':args.returned_model or args.model,
      'max_tokens':args.max_tokens,'token_limit_field':args.token_limit_field,'reasoning_effort':args.reasoning_effort,
      'image_detail':'default' if provider=='codex' else args.image_detail,
      'timeout':args.timeout if args.timeout is not None else (1800 if provider=='codex' else 120 if provider=='ferry' else 2400),
      'queue_timeout':args.queue_timeout,'attempts':args.attempts or (4 if provider=='chat' else 3),'tool_policy':POLICY,
      'output_limit_kind':'posthoc' if provider=='codex' else 'request'}
    jobs=[];ids=set()
    for row in read_jsonl(args.requests):
        if args.case_id and row['case_id'] not in args.case_id:continue
        if row['case_id'] in ids:raise ValueError('Duplicate request ID: use a separate output directory per representation')
        ids.add(row['case_id'])
        job={k:row[k] for k in ('case_id','task','representation','prompt_version','representation_version','system_text','user_text')}
        job.update(model=args.model,prompt_style=row['prompt_version'].rsplit('_',1)[-1])
        if job['representation']=='image':
            path=Path(row['image_path'])
            if not path.is_absolute():path=args.requests.parent/path
            raw=path.read_bytes()
            if not raw.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('Expected PNG input')
            expected=row.get('image_sha256')
            if expected and sha(raw)!=expected:raise ValueError('PNG checksum mismatch')
            job.update(image_path=str(path.resolve()),image_sha256=sha(raw))
        jobs.append(job)
    if not jobs or (args.case_id and set(args.case_id)-ids):raise ValueError('No requests or unknown selected case IDs')
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol={'version':'understanding-run-v1','config':config,'jobs_sha256':sha(encode(jobs)),'cases':len(jobs)}
        path=args.out/'protocol.json'
        if path.exists() and json.loads(path.read_text())!=protocol:raise ValueError('Output directory belongs to a different experiment')
        save(path,protocol)
        (args.out/'jobs.jsonl').write_bytes(b''.join(encode(j)+b'\n' for j in jobs))
        # Receipts are authoritative. Rebuild JSONL after interruption before
        # appending new results; finished errors are not automatically rerun.
        completed={}
        for job in jobs:
            receipt=args.out/'cases'/sha(job['case_id'].encode())[:24]/'response.json'
            if receipt.exists():
                row=json.loads(receipt.read_text())
                if row['request_digest']!=sha(encode({'job':job,'config':config})):raise ValueError('Receipt digest mismatch')
                completed[job['case_id']]=row
        with (args.out/'results.jsonl').open('wb') as results:
            for row in completed.values():results.write(encode(row)+b'\n')
            results.flush()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                pending=[j for j in jobs if j['case_id'] not in completed]
                futures=[pool.submit(run_one,j,config,args.out,key) for j in pending]
                for future in as_completed(futures):
                    row=future.result();results.write(encode(row)+b'\n');results.flush()
                    print(json.dumps({k:row.get(k) for k in ('case_id','provider','status','error_type','elapsed_s')}),flush=True)
        print(f"Complete: {len(jobs)} requests; results in {args.out/'results.jsonl'}",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requests',type=Path,required=True);parser.add_argument('--model',required=True)
    parser.add_argument('--provider',choices=('chat','ferry','codex'),default='chat')
    parser.add_argument('--base-url');parser.add_argument('--api-key-env',default='CHAT_API_KEY')
    parser.add_argument('--returned-model',help='Explicit expected returned identifier when the gateway uses a model alias')
    parser.add_argument('--max-tokens',type=int,default=65536)
    parser.add_argument('--token-limit-field',choices=('max_tokens','max_completion_tokens'),default='max_tokens')
    parser.add_argument('--reasoning-effort',default='high',help="Use 'omit' only for endpoints without this parameter; recorded as a protocol difference")
    parser.add_argument('--image-detail',choices=('high','low','auto','default'),default='high')
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--timeout',type=float)
    parser.add_argument('--queue-timeout',type=float,default=14400);parser.add_argument('--attempts',type=int)
    parser.add_argument('--case-id',action='append');parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if any(n is not None and (not math.isfinite(n) or n<=0) for n in (args.workers,args.max_tokens,args.timeout,args.queue_timeout,args.attempts)):
        parser.error('Limits must be positive and finite')
    try:execute(args)
    except (ValueError,BlockingIOError) as error:parser.exit(2,str(error)+'\n')

if __name__=='__main__':main()
