"""Fresh native VLA; the matched-prefix opt-in also matches noise by call ordinal."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from rpent.robots.components.pi05_vla_server import Pi05VLAFacade
p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True);p.add_argument('--audit',type=Path,required=True);a=p.parse_args()
def record(event,**extra):
 cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
 gpu=[hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for x in torch.cuda.get_rng_state_all()]
 with a.audit.open('a') as f:f.write(json.dumps({'event':event,'time_unix':time.time(),'pid':os.getpid(),'cpu_rng_sha256':cpu,'cuda_rng_sha256':gpu,**extra})+'\n')
class ObservedNative(Pi05VLAFacade):
 predict_index=0
 def predict(self,obs,options=None):
  lock=os.environ.get('PYRUA_PRO2_MATCHED_VLA_SEED')
  self.predict_index+=1
  rng_control={}
  if lock is not None:
   call_seed=int(lock)+self.predict_index-1
   torch.manual_seed(call_seed)
   rng_control={'matched_ordinal':self.predict_index,'seed':call_seed}
  record('before_predict',mode=(options or {}).get('mode','eval'),**rng_control)
  result=super().predict(obs,options)
  record('after_predict',shape=list(result.shape),action_sha256=hashlib.sha256(np.asarray(result).tobytes()).hexdigest())
  return result
model=ObservedNative(model_path=os.environ['PI05_CHECKPOINT_PATH'],embodiment='libero')
record('ready',reset_methods=[k for k in model._rpc if 'reset' in k],lifecycle='fresh per episode; author historical lifecycle unknown')
model.serve(transport='http',host='127.0.0.1',port=a.port,parent_watch=False)
