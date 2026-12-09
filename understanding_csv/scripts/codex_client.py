"""Native Codex transport using the caller's existing ChatGPT login.

OpenAI API overrides are removed from the isolated inference subprocess.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from codex_tool_policy import audit_tool_events

FORBIDDEN={'command_execution','file_change','mcp_tool_call','web_search','collab_tool_call',
           'tool_call','dynamic_tool_call','image_generation','reasoning_tool_call'}

DISABLED=['memories','external_agent_memory_import','hooks','shell_tool','unified_exec','apps',
          'plugins','browser_use','browser_use_external','multi_agent','multi_agent_v2','view_image','sleep_tool']

def digest(b): return hashlib.sha256(b).hexdigest()

def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def codex(j,d):
    if j['representation']=='image':assert digest(Path(j['image_path']).read_bytes())==j['image_sha256']
    with tempfile.TemporaryDirectory(prefix='understanding-isolated-',dir='/tmp') as temp:
        system=Path(temp)/'system.txt';system.write_text(j['system_text'])
        cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules']
        for name in DISABLED:cmd+=['--disable',name]
        cmd+=['--skip-git-repo-check','--sandbox','read-only','--model',j['requested_model'],
              '-c','model_provider="openai"','-c','model_reasoning_effort='+json.dumps(j['reasoning_effort']),
              '-c','approval_policy="never"','-c','project_doc_max_bytes=0','-c','web_search="disabled"',
              '-c',f'model_instructions_file={json.dumps(str(system))}','-C',temp,'--json']
        if j['representation']=='image':
            image=Path(temp)/'spectrogram.png';shutil.copy2(j['image_path'],image);cmd+=['--image',str(image)]
        cmd+=['--','-']
        save(d/'invocation.json',{'argv':cmd,'selected_model':j['requested_model'],
                                'user_text_sha256':digest(j['user_text'].encode()),
                                'image_sha256':j.get('image_sha256')})
        with (d/'events.jsonl').open('w') as out,(d/'stderr.txt').open('w') as err:
            process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=out,stderr=err,text=True, env={k:v for k,v in os.environ.items() if k not in ('OPENAI_API_KEY','OPENAI_BASE_URL','OPENAI_API_BASE')})
            try:process.communicate(input=j['user_text'],timeout=j.get('timeout',1800))
            except subprocess.TimeoutExpired:
                process.kill();process.wait();raise
    answer='';rid=usage=None;finished=False;tools=[];errors=[]
    for line in (d/'events.jsonl').read_text().splitlines():
        try:event=json.loads(line)
        except ValueError:continue
        kind=event.get('type')
        if kind=='thread.started':rid=event.get('thread_id')
        elif kind=='error':errors.append(event.get('message'))
        elif kind in ('item.started','item.completed'):
            item=event.get('item',{});item_type=item.get('type','')
            if item_type in FORBIDDEN or 'tool_call' in item_type:tools.append(item)
            if kind=='item.completed' and item_type=='agent_message':answer=item.get('text','')
        elif kind=='turn.completed':finished=True;usage=event.get('usage')
    if process.returncode or not finished:
        raise RuntimeError('Codex incomplete: '+str(errors or (d/'stderr.txt').read_text()[-600:]))
    tool_audit=audit_tool_events(tools)
    error='tool_use' if not tool_audit['accepted'] else 'empty_answer' if not answer.strip() else None
    if (usage or {}).get('output_tokens',0)>j['output_token_limit']:error='posthoc_output_budget_exceeded'
    return {'status':'error' if error else 'ok','error_type':error,'answer_text':answer,
      'gateway_model':None,'model_verification':'exact --model selected; CLI does not expose independent returned checkpoint',
      'finish_reason':'stop','usage':usage,'request_id':rid,'http_status':None,'tool_events':tools,'tool_audit':tool_audit}
