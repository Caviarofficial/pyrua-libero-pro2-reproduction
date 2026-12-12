"""Offline fixed-observation qualification; resets are never used by formal runs."""
import argparse,hashlib,json,os,random
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--old-endpoint');p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
from rpent.robots.components.pi05_vla_client import _encode_obs_libero
folder=Path(os.environ['PYRUA_STUDY_ROOT'])/'vla-rng-qualification-observation'
meta=json.loads((folder/'observation.json').read_text())
with np.load(folder/'observation.npz') as z:obs={k:z[k] if k in z else None for k in ['main_images','wrist_images','extra_view_images','states']}
obs['task_descriptions']=meta['task_descriptions'];wire=_encode_obs_libero(obs)
if a.old_endpoint:
 from rpent.utils.rpc.http_rpc import HttpRpcClient
 client=HttpRpcClient(a.old_endpoint)
 def predict(seed):
  client.call('study.reset_rng',args=(seed,),timeout_s=30)
  return client.call('vla.predict',args=(wire,{'mode':'eval'}),timeout_s=180)
else:
 import torch
 from rpent.robots.components.pi05_vla_server import Pi05VLAFacade
 model=Pi05VLAFacade(model_path=os.environ['PI05_CHECKPOINT_PATH'],embodiment='libero')
 def predict(seed):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  return model.predict(wire,{'mode':'eval'})
actions={f'seed{s}':np.asarray(predict(s)) for s in [0,1,2,0]}
# A repeated seed is a diagnostic only; formal native service never accepts resets.
np.savez(a.out/'actions.npz',**actions)
report={'seeds':[0,1,2],'observation_sha256':hashlib.sha256((folder/'observation.npz').read_bytes()).hexdigest(),'wire':{k:{'shape':list(v.shape),'sha256':hashlib.sha256(v.tobytes()).hexdigest()} if isinstance(v,np.ndarray) else str(v) for k,v in wire.items()},'actions':{k:{'shape':list(v.shape),'finite':bool(np.isfinite(v).all()),'sha256':hashlib.sha256(v.tobytes()).hexdigest()} for k,v in actions.items()},'real_model_calls':0,'simulator_actions':0}
(a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
