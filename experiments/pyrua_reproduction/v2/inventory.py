"""Freeze actual imports, public sources, task assets and protocol parameters."""
import os,json,hashlib,importlib,importlib.metadata,subprocess
from pathlib import Path
root=Path(os.environ['PYRUA_FORMAL_ROOT']);here=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
modules={}
for name in ['rpent','pyrualean','openai_codex','rlinf','rlinf.envs.libero.libero_env','rlinf.envs.libero.venv','rlinf.models.embodiment.openpi.openpi_action_model','openpi','sam3','liberopro.liberopro','torch','torchvision','mujoco','robosuite','transformers','mcp']:
 m=importlib.import_module(name);file=getattr(m,'__file__',None);modules[name]={'file':file,'sha256':sha(file) if file else None,'version':str(getattr(m,'__version__','not defined'))}
from liberopro.liberopro import get_libero_path
from liberopro.liberopro.benchmark import get_benchmark
allocation=json.loads((root/'allocation.json').read_text());assets=[]
for suite,taskid in sorted({(r['suite'],r['task']) for r in allocation['rows']}|{(allocation['acceptance']['suite'],allocation['acceptance']['task'])}):
 suiteobj=get_benchmark(suite)();task=suiteobj.get_task(taskid);files={}
 for kind,filename in [('bddl_files',task.bddl_file),('init_states',task.init_states_file)]:
  p=Path(get_libero_path(kind))/task.problem_folder/filename
  assert p.is_file(),p
  files[kind]={'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
 assets.append({'suite':suite,'task':taskid,'language':task.language,'trials':len(suiteobj.get_task_init_states(taskid)),'files':files})
versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata.get('Name')}
files={}
vendor=Path(os.environ['PYRUA_REPRO_ROOT'])/'vendor/src'
bases=[here,root/'rpent/rpent',root/'rpent/robots/libero',root/'pyrua/src/pyrualean',root/'venv/lib/python3.11/site-packages/rlinf',vendor/'LIBERO-PRO-d1e11fb181b8544487d27742c0caa3a4d46452ad/liberopro/liberopro',vendor/'LIBERO-a8323074d93a09e32bd898630a70531b1f51bc77/libero',vendor/'openpi-a560f4dd8205b8423ecd4c8a0fabb5f54140b8a0/src/openpi',vendor/'sam3-c1f6b1e83967c912f675d8975d437ccdc41e17d8/sam3']
for base in bases:
 # Benchmark data and meshes are not source code; selected BDDL/init-state
 # files and the actually compiled XML/state are frozen separately.
 for directory, children, names in os.walk(base):
  children[:]=[n for n in children if n not in {'__pycache__','.git','bddl_files','init_files','datasets','assets','tests'}]
  for name in names:
   p=Path(directory)/name
   if p.suffix in {'.py','.md','.json','.sh'}:files[str(p)]=sha(p)
 for p in (base/'assets').glob('*.py'):files[str(p)]=sha(p)
for p in [root/'allocation.json',root/'protocol.json',root/'liberopro-config/config.yaml']:
 files[str(p)]=sha(p)
tokenizer=Path(os.environ['OPENPI_DATA_HOME'])/'big_vision/paligemma_tokenizer.model'
files[str(tokenizer)]=sha(tokenizer)
report={'modules':modules,'distributions':versions,'sources':{name:{'commit':subprocess.check_output(['git','-C',str(root/name),'rev-parse','HEAD'],text=True).strip(),'status':subprocess.check_output(['git','-C',str(root/name),'status','--porcelain'],text=True)} for name in ['rpent','pyrua']},'task_assets':assets,'source_hashes':files,'environment':{k:os.environ.get(k) for k in ['PYTHONPATH','RPENT_ROOT','RPENT_REPO_ROOT','RPENT_RLINF_ROOT','LIBERO_TYPE','ROBOT_PLATFORM','LIBERO_CONFIG_PATH','LIBERO_PRO_ASSET_PATH','XLA_PYTHON_CLIENT_PREALLOCATE','MUJOCO_GL','PYOPENGL_PLATFORM','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','PYTHONHASHSEED','PYRUA_CONSTRUCTOR_SEED','PI05_CHECKPOINT_PATH','SAM3_CHECKPOINT_PATH']},'scope':'Actual local lock; shared immutable dependency files explicitly recorded, no claim to authors historical lock.'}
(root/'audit/runtime-inventory.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'modules':len(modules),'task_assets':len(assets),'source_files':len(files),'source_versions':report['sources']}),flush=True)
