"""Environment-only snapshots and a fixed physical-action replay, no planner/VLA."""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--task',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--constructor-seeded',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 from robots.libero.env_server import make_env,LiberoEnvFacade
 from rlinf.envs.libero.utils import benchmark
 if a.constructor_seeded:
  import random
  random.seed(a.seed);np.random.seed(a.seed)
 env=make_env(a.task,a.seed,a.suite);facade=LiberoEnvFacade(env,meta={})
 def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
 def command(cmd,data=None):
  w=env.env.workers[0];w.parent_remote.send([cmd,data]);return w.parent_remote.recv()
 try:
  obs,_=env.reset();from robots.libero.env_server import to_numpy_tree
  obs=to_numpy_tree(obs);snapshot=command('study_snapshot');state=np.asarray(snapshot['state']);np.save(a.out/'settled-state.npy',state)
  # Read-only native env_call; XML and full state are never agent inputs.
  xml=snapshot['xml']
  if isinstance(xml,bytes):xml=xml.decode()
  (a.out/'scene.xml').write_text(str(xml))
  suite=benchmark.get_benchmark(a.suite)();task=suite.get_task(a.task);trials=len(suite.get_task_init_states(a.task));rid=sum(len(suite.get_task_init_states(i)) for i in range(a.task))+a.seed%trials
  np.savez_compressed(a.out/'observation.npz',**{k:v for k,v in obs.items() if isinstance(v,np.ndarray)})
  report={'suite':a.suite,'task':a.task,'seed':a.seed,'constructor_seeded':a.constructor_seeded,'reset_id':rid,'language':facade.get_task_language(),'initial_state_sha256':digest(state),'xml_sha256':hashlib.sha256(str(xml).encode()).hexdigest(),'obs':{k:{'shape':list(v.shape),'sha256':digest(v)} for k,v in obs.items() if isinstance(v,np.ndarray)},'task_descriptor':str(task)}
  actions=np.zeros((10,7),dtype=np.float32);actions[:,-1]=-1
  predicates=[]
  for action in actions:
   _,_,term,trunc,_=env.step(action[None]);predicates.append({'terminated':bool(np.asarray(term).any()),'truncated':bool(np.asarray(trunc).any())})
  final=np.asarray(command('get_sim_state'));np.save(a.out/'replay-final-state.npy',final);np.save(a.out/'fixed-actions.npy',actions);report['replay']={'actions_sha256':digest(actions),'final_state_sha256':digest(final),'predicates':predicates}
  (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
 finally:facade.close()

if __name__ == "__main__": main()
