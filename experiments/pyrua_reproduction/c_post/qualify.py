"""Behavioral qualification of the isolated C API, including real physics."""
import argparse,json,os,sys,tempfile,hashlib,ast
from pathlib import Path
from types import SimpleNamespace
from pyrualean.libero import LiberoRobot
from pyrualean.postcondition import checked_motion,MotionNotReached
from pyrualean._backend import EpisodeFinished,ToolError,Ledger
from pyrualean.arms import ArmToolkit
W=Path('/home/caviar/agentic robot');R=W/'reports/pyrua-cpost-pilot-20261211';BASE=Path(os.environ['PYRUA_BASELINE_ROOT']);checks=[]
def check(name,ok,detail=None):
 checks.append({'name':name,'passed':bool(ok),'detail':detail})
 if not ok:raise AssertionError(name)
def unit():
 for method in ['move_to','move_pose']:
  for reached,term,trunc in [(True,False,False),(False,False,False),(False,True,False),(False,False,True)]:
   calls=[];result=SimpleNamespace(reached=reached,terminated=term,truncated=trunc,final_eef_pos=(0.,0.,.2),final_dist_m=.03,steps_used=9)
   robot=SimpleNamespace(**{method:lambda xyz,**kw:(calls.append((xyz,kw)) or result)})
   args={'gripper':1.,'tol':.007,'max_steps':9,'step_clip':.01};interrupted=False
   try:r=checked_motion(robot,method,[0.,0.,.3],args);check(f'{method} preserves native result {reached,term,trunc}',r is result)
   except MotionNotReached as exc:interrupted=True;check('physical changes and context retained','physical_changes_retained' in str(exc) and 'final_eef_pos' in str(exc))
   check(f'{method} exactly one unchanged native call {reached,term,trunc}',calls==[([0.,0.,.3],args)])
   check(f'{method} interrupt decision {reached,term,trunc}',interrupted==(not reached and not term and not trunc))
  for err in [ToolError(method,'service unavailable'),ValueError('invalid'),EpisodeFinished('timeout'),EpisodeFinished('cancelled')]:
   def boom(*a,**k):raise err
   try:checked_motion(SimpleNamespace(**{method:boom}),method,[0,0,.3],{});raise AssertionError('swallowed error')
   except BaseException as got:check(f'{method} preserves {type(err).__name__}',got is err)
 # Full native cell machinery, not just wrapper mocks.
 sys.path.insert(0,str(BASE/'pyrua/tests'));from conftest import FakeLiberoBackend
 backend=FakeLiberoBackend();robot=LiberoRobot(backend);arm=ArmToolkit(robot,arm='cells',workspace=Path(tempfile.mkdtemp()),images='on-demand',feedback='pure')
 output=arm.execute_tool('python',{'code':'robo.checked_move_to([0,0,1.5],gripper=1,max_steps=5)\nrobo.set_gripper(-1)'}).result
 check('native cell stops later statement','MotionNotReached' in output.get('exception','') and all(x[0]!='set_gripper' for x in backend.calls),output)
 check('native cell keeps motion ledger',any(x[0]=='move_to' for x in backend.calls) and robot._ledger.env_steps()>0)
 output=arm.execute_tool('python',{'code':'print(robo.checked_move_to([0,0,.6],gripper=1))\nprint(robo.set_gripper(-1))'}).result
 check('later cells still operate',not output.get('exception') and any(x[0]=='set_gripper' for x in backend.calls))
 old=ast.parse((BASE/'pyrua/src/pyrualean/libero.py').read_text());new=ast.parse(Path(sys.modules['pyrualean.libero'].__file__).read_text())
 def methods(tree):return {n.name:ast.dump(n,include_attributes=False) for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='LiberoRobot' for n in c.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
 a,b=methods(old),methods(new);check('all native methods AST-identical',all(b[k]==v for k,v in a.items()));check('only two public methods added',set(b)-set(a)=={'checked_move_to','checked_move_pose'})

def physics(out,suite,task,method):
 from pyrualean.hosts.rpent_libero import boot,Cell,dump_card
 from pyrualean.hosts.common import RpentBackend
 toolkit=None;daemons=[]
 try:
  cell=Cell(suite,task,0,cuda_device=0);toolkit,daemons=boot(cell,out,env_only=True);backend=RpentBackend(toolkit);ledger=Ledger();robot=LiberoRobot(backend,ledger=ledger);arm=ArmToolkit(robot,arm='cells',workspace=out/'workspace',images='on-demand',feedback='pure')
  pos=robot.state().eef_pos;target=[pos[0],pos[1],pos[2]+.025]
  first=arm.execute_tool('python',{'code':f'print(robo.checked_{method}({target!r},gripper=1,max_steps=80))\nprint(robo.set_gripper(-1,steps=2))'}).result
  check(suite+' real reachable continues',not first.get('exception') and ledger.records[-1].tool=='set_gripper',first)
  pos=robot.state().eef_pos;target=[pos[0],pos[1],pos[2]+.35];count=sum(x.tool=='set_gripper' for x in ledger.records)
  second=arm.execute_tool('python',{'code':f'robo.checked_{method}({target!r},gripper=1,max_steps=1,tol=.0001)\nrobo.set_gripper(-1,steps=2)'}).result
  check(suite+' real incomplete blocks next grip','MotionNotReached' in second.get('exception','') and sum(x.tool=='set_gripper' for x in ledger.records)==count,second)
  native=next(x for x in reversed(ledger.records) if x.tool==method);check(suite+' actual steps retained',native.env_steps>0 and native.kwargs['gripper']==1.)
  check(suite+' no model/VLA/extra perception',not any(x.tool in ['pi0_pick','pi0_doubled','segment','artifact'] for x in ledger.records))
  ledger.write_jsonl(out/'calls.jsonl')
 finally:
  if toolkit is not None:toolkit.close()
  for d in reversed(daemons):d.stop()

def main():
 p=argparse.ArgumentParser();p.add_argument('--physics',action='store_true');a=p.parse_args();os.environ['PYRUA_POST_AUDIT']=str(R/'qualification-postcondition.jsonl');unit()
 if a.physics:
  root=Path(os.environ['PYRUA_PILOT_ROOT'])/'qualification';root.mkdir(exist_ok=True)
  for suite,task,method in [('libero_object_swap',2,'move_to'),('libero_spatial_swap',0,'move_pose')]:physics(root/(suite+'-'+method),suite,task,method)
 report={'passed':all(x['passed'] for x in checks),'physics_executed':a.physics,'checks':checks,'model_calls':0,'baseline_modified':False};(R/'qualification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('QUALIFICATION PASS',len(checks),flush=True)
if __name__=='__main__':main()
