"""Audit wire receipts, native verdict and complete model trace independently."""
import base64,hashlib,io,json
from pathlib import Path
from PIL import Image
from accounting import episode
EXPECTED_BASE='3b08633fa672906666659d764864dfda1d7af5b5111ea5817c8f46e5de4e1a8d'
def audit(folder,arm):
 folder=Path(folder);result=episode(folder);checks=[]
 def check(name,passed,detail=None):checks.append({'name':name,'passed':bool(passed),'detail':detail})
 wire=[json.loads(l) for l in (folder/'requests.jsonl').read_text().splitlines()];requests=[r for r in wire if r['event']=='request_admitted'];completed=[r for r in wire if r['event']=='response_completed'];usageids=set();images=0;badimages=0;compactions=[];badreads=[];calls=[];prompts=[];base=[]
 for path in (folder/'rollout-evidence').rglob('*.jsonl'):
  for line in path.open():
   event=json.loads(line);p=event.get('payload') or {}
   if event.get('type')=='session_meta':
    v=p.get('base_instructions');text=v.get('text','') if isinstance(v,dict) else (v or '');base.append(hashlib.sha256(text.encode()).hexdigest())
   if event.get('type')=='token_usage_record':usageids.add(p.get('response_id'))
   if event.get('type')=='compacted' or (event.get('type')=='event_msg' and p.get('type') in {'context_compacted','compaction_started'}):compactions.append(event.get('type'))
   if event.get('type')!='response_item':continue
   if p.get('type')=='function_call':
    name=p.get('name','');arguments=p.get('arguments','');calls.append({'name':name,'namespace':p.get('namespace'),'arguments':arguments})
    if name in ['reset','set_object_pose','articulate_to','js_move_to','carry_object']:badreads.append('forbidden primitive '+name)
    if name.endswith(('read_text_file','list_dir')) and any(x in arguments for x in ['MEMORY.md','task_only/','/suite/','formal-v1','/reports/']):badreads.append(arguments)
   blocks=p.get('content',[]) if p.get('type')=='message' else p.get('output',[]) if p.get('type')=='function_call_output' else []
   for block in blocks if isinstance(blocks,list) else []:
    if block.get('type')=='input_image':
     images+=1;url=block.get('image_url','');url=url.get('url','') if isinstance(url,dict) else url
     if url.startswith('data:image/'):
      try:
       raw=base64.b64decode(url.split(',',1)[1],validate=True)
       with Image.open(io.BytesIO(raw)) as im:im.verify()
      except Exception:badimages+=1
    text=block.get('text','')
    if p.get('role')=='user' and ('ROLE AND EVALUATION' in text or '# API reference (the `robo` object)' in text):prompts.append(text)
 check('wire high and original base',bool(requests) and all(r.get('reasoning',{}).get('effort')=='high' and r.get('model')=='gpt-6-astra' and r.get('instructions_sha256')==EXPECTED_BASE for r in requests))
 check('no extra account/image-generation tools',all('image_generation' not in r['tool_types'] and not any('image_gen' in str(n) or 'codex_apps' in str(n) for n in r['tool_names']) for r in requests))
 check('receipt identity and usage',usageids=={r['response_id'] for r in completed} and len(usageids)==len(completed) and result['usage_complete'])
 check('protocol and real request budget',result['protocol_valid'] and 0<len(requests)<=40)
 check('typed image payloads',images>0 and badimages==0,{'images':images,'bad_images':badimages})
 check('no memory/cross-episode reads or prohibited primitives',not badreads,badreads)
 check('no context compaction',not compactions,compactions)
 check('actual task prompt',len(prompts)==1 and not any(x in prompts[0] for x in ['{{','READ MEMORY','seed-0 reference','Save the audit','write the audit','task_only/']) if prompts else False)
 check('fresh native VLA, no reset method', (folder/'native-vla-rng.jsonl').exists())
 if (folder/'native-vla-rng.jsonl').exists():
  rng=[json.loads(l) for l in (folder/'native-vla-rng.jsonl').read_text().splitlines()];check('native VLA lifecycle receipt',bool(rng) and rng[0]['event']=='ready' and not rng[0]['reset_methods'])
 check('initial scene diagnostic receipt',(folder/'state-audit/initial-state.json').exists())
 state=json.loads((folder/'episode/states.json').read_text())['steps'] if (folder/'episode/states.json').exists() else []
 check('physical action/state trace',len(state)>1)
 check('native success predicates consistent',bool(state) and any(s.get('terminated') for s in state)==bool(state[-1].get('terminated')))
 if arm=='B' and (folder/'episode/result.json').exists():
  native=json.loads((folder/'episode/result.json').read_text());check('native B verdict and sandbox flags',native['environment_success']==result['physical_success'] and not native.get('generation',{}).get('sandbox_flags'))
 if prompts:(folder/'actual-task-prompt.txt').write_text(prompts[0])
 (folder/'model-tool-calls.json').write_text(json.dumps(calls,ensure_ascii=False,indent=2)+'\n')
 report={'passed':all(c['passed'] for c in checks),'checks':checks,**result};(folder/'episode-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');return report
