"""One isolated episode: native interfaces, real request cap, owned services."""
import argparse,hashlib,json,os,shutil,signal,socket,subprocess,tempfile,time
from pathlib import Path
from request_guard import RequestGuard
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['PYRUA_FORMAL_ROOT'])
CATALOG=ROOT/'pyrua/src/pyrualean/codex-catalog-gpt-6-astra-fallback.json'
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def terminate(process):
 if process and process.poll() is None:
  os.killpg(process.pid,signal.SIGTERM)
  try:process.wait(timeout=30)
  except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)
def free_port():
 with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
def start_services(out,env):
 from rpent.utils.rpc.http_rpc import HttpRpcClient
 services=[];endpoints={}
 try:
  for name in ['vla','sam3']:
   port=free_port();endpoints[name]=f'http://127.0.0.1:{port}'
   command=([env['PYRUA_PYTHON'],str(HERE/'native_vla.py'),'--port',str(port),'--audit',str(out/'native-vla-rng.jsonl')] if name=='vla' else [env['PYRUA_PYTHON'],'-m','rpent.robots.components.sam3_server','--transport','http','--host','127.0.0.1','--port',str(port)])
   with (out/f'{name}-service.log').open('wb') as log:process=subprocess.Popen(command,env=env,cwd=env['RPENT_ROOT'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   services.append(process);deadline=time.monotonic()+300
   while True:
    if process.poll() is not None:raise RuntimeError(f'{name} service exited; see owned log')
    try:
     if HttpRpcClient(endpoints[name]).call('healthz',timeout_s=2).get('status')=='ok':break
    except Exception:pass
    if time.monotonic()>deadline:raise TimeoutError(f'{name} startup')
    time.sleep(1)
  write(out/'services.json',{'pids':[p.pid for p in services],'endpoints':endpoints,'lifecycle':'fresh per episode; no RNG reset RPC','author_historical_lifecycle':'unavailable'})
  return services,endpoints
 except BaseException:
  for process in services:terminate(process)
  raise
def home_config(out,guard,arm,workspace):
 temp=Path(tempfile.mkdtemp(prefix='pyrua-v2-episode-'));home=temp/'codex';user=temp/'user';home.mkdir();user.mkdir()
 auth=Path('/tmp/pyrua-execution-codex-home/auth.json');shutil.copyfile(auth,home/'auth.json');(home/'auth.json').chmod(0o600)
 auth_mode=json.loads(auth.read_text()).get('auth_mode')
 if auth_mode not in {'chatgpt','apikey'}:raise RuntimeError('Unknown authentication mode')
 guard.upstream='https://chatgpt.com/backend-api/codex' if auth_mode=='chatgpt' else 'https://api.openai.com/v1'
 retry='request_max_retries = 10\nstream_max_retries = 10\n' if arm=='B' else ''
 config=f'''model = "gpt-6-astra"
model_provider = "study_guard"
model_reasoning_effort = "high"
model_auto_compact_token_limit = 945000
model_catalog_json = {json.dumps(str(CATALOG))}
approval_policy = "never"
project_doc_max_bytes = 0
[features]
memories = false
shell_snapshot = false
apps = false
plugins = false
image_generation = false
[model_providers.study_guard]
name = "OpenAI"
base_url = "{guard.url}"
requires_openai_auth = true
wire_api = "responses"
supports_websockets = false
{retry}'''
 (home/'config.toml').write_text(config);(out/'codex-config.toml').write_text(config);(out/'codex-home-location.txt').write_text(str(home)+'\n')
 # Bind only this episode's scratch dir and individual B input/output files.
 write(home/'isolation.json',{'cwd':str(workspace),'read_only':[str(CATALOG)],'writable':[str(user),str(workspace)]})
 return home,user,auth_mode

def main():
 p=argparse.ArgumentParser();p.add_argument('arm',choices=['A','B','probe']);p.add_argument('--out',type=Path,required=True);p.add_argument('--suite',default='libero_spatial_swap');p.add_argument('--task',type=int,default=7);p.add_argument('--seed',type=int,default=2);a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
 guard=RequestGuard('https://chatgpt.com/backend-api/codex',1 if a.arm=='probe' else 40,out/'requests.jsonl');guard.start();process=None;services=[];home=None;rc=None;timed_out=False;exception=None
 scratch=Path(tempfile.mkdtemp(prefix='pyrua-v2-workspace-'));workspace=scratch/'workspace';workspace.mkdir()
 try:
  home,user,auth_mode=home_config(out,guard,a.arm,workspace)
  env={**os.environ,'CODEX_HOME':str(home),'HOME':str(user),'NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost','PYRUA_AUDIT_DIR':str(out/'state-audit')}
  python,codex=env['PYRUA_PYTHON'],env['CODEX_BIN'];output=out/'episode'
  if a.arm=='probe':
   command=[codex,'exec','--skip-git-repo-check','--json','--sandbox','read-only','Reply with exactly CONFIG_OK. Do not use tools.'];cwd=workspace
  else:
   services,endpoints=start_services(out,env)
   common=['--suite',a.suite,'--task',str(a.task),'--seed',str(a.seed),'--model','gpt-6-astra','--cuda-device','0','--vla-endpoint',endpoints['vla'],'--sam3-endpoint',endpoints['sam3']]
   if a.arm=='A':
    guides=workspace/'robots/libero/guides';guides.mkdir(parents=True)
    for guide in (Path(env['RPENT_ROOT'])/'robots/libero/guides').glob('*.md'):shutil.copyfile(guide,guides/guide.name)
    shutil.copyfile(Path(env['RPENT_ROOT'])/'robots/libero/env_server.py',workspace/'robots/libero/env_server.py')
    memory=workspace/'empty-memory';memory.mkdir();(memory/'MEMORY.md').touch()
    env['RPENT_REPO_ROOT']=str(workspace)
    env['PYRUA_FILE_ROOTS']=json.dumps([str(workspace),str(output)])
    command=[python,'-m','rpent.cli.main','--robot','libero',*common,'--planner','codex','--reasoning-effort','high','--max-turns','100000','--planner-timeout-s','7200','--memory-profile','local','--memory-dir',str(memory),'--output-dir',str(output)];cwd=workspace
   else:
    # play owns its own workspace; tell the CLI mount wrapper that exact path.
    workspace=output/'workspace';workspace.mkdir(parents=True)
    spec=json.loads((home/'isolation.json').read_text());spec['cwd']=str(workspace);spec['writable']=[str(user),str(workspace)];write(home/'isolation.json',spec)
    command=[python,'-m','pyrualean','play','--robot','libero','--arm','cells','--runtime','codex',*common,'--reasoning','high','--primitives','full','--guides','--images','on-demand','--feedback','pure','--max-turns','100000','--budget-s','7200','--codex-bin',codex,'--codex-home',str(home),'--out',str(output)];cwd=ROOT/'pyrua'
  manifest={'arm':a.arm,'suite':a.suite,'task':a.task,'seed':a.seed,'command':command,'cwd':str(cwd),'auth_mode':auth_mode,'upstream':guard.upstream,'model':'gpt-6-astra','reasoning':'high','model_call_limit':guard.limit,'cell_message_secondary_limit':100000,'wall_clock_s':7200,'auto_compact_token_limit':945000,'retries':{'request':10,'stream':10} if a.arm=='B' else 'native CLI defaults; not overridden','transport_extra_timeout':None,'vla_rng_reset':False,'constructor_seed_workaround':env.get('PYRUA_CONSTRUCTOR_SEED')=='1','codex_version':subprocess.check_output([codex,'--version'],text=True).strip(),'started_unix':time.time()};write(out/'launch.json',manifest)
  with (out/'stdout.log').open('wb') as stdout,(out/'stderr.log').open('wb') as stderr:
   process=subprocess.Popen(command,cwd=cwd,env=env,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,start_new_session=True)
   try:rc=process.wait(timeout=180 if a.arm=='probe' else 7350)
   except subprocess.TimeoutExpired:timed_out=True;terminate(process);rc=process.returncode
 except Exception as exc:
  exception=type(exc).__name__;write(out/'runtime-exception.json',{'exception_type':exception,'message':str(exc) if isinstance(exc,(TimeoutError,RuntimeError)) else 'See owned stderr logs'})
 finally:
  terminate(process)
  for service in reversed(services):terminate(service)
  if home:
   if (home/'sessions').exists():shutil.copytree(home/'sessions',out/'rollout-evidence')
   # Never leave copied credentials behind in completed episode homes.
   (home/'auth.json').unlink(missing_ok=True)
  rows=[json.loads(l) for l in guard.ledger.read_text().splitlines()] if guard.ledger.exists() else []
  errors=[r for r in rows if r['event'] in {'transport_error','upstream_error'}];complete=[r for r in rows if r['event']=='response_completed'];component=[]
  for rollout in (out/'rollout-evidence').rglob('*.jsonl'):
   for line in rollout.open():
    event=json.loads(line);payload=event.get('payload') or {}
    if event.get('type')!='response_item' or payload.get('type')!='function_call_output':continue
    blocks=payload.get('output',[])
    for block in blocks if isinstance(blocks,list) else []:
     text=block.get('text','')
     for marker in ['segmentation service call failed','CUDA out of memory','mat1 and mat2 must have the same dtype','Connection refused']:
      if marker in text:component.append(marker)
  report={'arm':a.arm,'returncode':rc,'forwarded_attempts':guard.forwarded,'denied':guard.denied,'completed_receipts':len(complete),'errors':errors,'component_errors':component,'outer_watchdog_fired':timed_out,'exception_type':exception,'stop_reason':'call_budget' if guard.denied else ('outer_watchdog' if timed_out else 'runtime_exit'),'finished_unix':time.time()}
  report['transport_passed']=not exception and not timed_out and len(complete)==guard.forwarded and 0<guard.forwarded<=guard.limit and not errors and not component and (rc==0 or guard.denied>0)
  write(out/'transport-report.json',report)
  if workspace.exists():shutil.copytree(workspace,out/'agent-workspace-evidence')
  guard.close();print(json.dumps(report),flush=True)
 if not report['transport_passed']:raise SystemExit(1)
if __name__=='__main__':main()
