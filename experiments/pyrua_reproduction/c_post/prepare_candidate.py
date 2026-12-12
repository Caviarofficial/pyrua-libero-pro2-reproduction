"""Create an isolated source copy; never edit frozen formal-v2."""
from pathlib import Path
import shutil,hashlib,json,difflib
W=Path('/home/caviar/agentic robot');BASE=Path('/media/caviar/CB11C1184414F5E2/agentic robot/pyrua-reproduction-20261211/formal-v2');ROOT=BASE.parent/'cpost-pilot-20261211';R=W/'reports/pyrua-cpost-pilot-20261211'
ROOT.mkdir(exist_ok=True)
for name in ['pyrua','rpent']:
 p=ROOT/name
 if not p.exists():p.symlink_to(BASE/name,target_is_directory=True)
SRC=ROOT/'candidate-src';SRC.mkdir(exist_ok=True);package=SRC/'pyrualean'
if package.exists():raise SystemExit('Candidate copy already exists; do not overwrite')
shutil.copytree(BASE/'pyrua/src/pyrualean',package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
helper=(W/'experiments/pyrua_reproduction/c_post/postcondition_impl.py').read_text();(package/'postcondition.py').write_text(helper)
p=package/'libero.py';old=p.read_text();marker='    # -- scripted motion ----------------------------------------------------\n';assert old.count(marker)==1
methods='''    def checked_move_to(self, xyz: list[float], gripper: float = -1.0, **kwargs: Any) -> Move:
        """Optional checked approach; identical native move_to and limits.

        Use when a later grasp/carry in this cell requires reaching this target.
        If position is not reached, MotionNotReached stops this cell and reports
        the measured outcome; physical changes remain. Re-observe and replan.
        No retry, extra observation, VLA call or reset is performed. For contact,
        probing, retreat and recovery where exact arrival is unnecessary, use
        original move_to and inspect its result. Native episode ends take priority.
        All kwargs are forwarded unchanged; see move_to for arguments.
        """
        from .postcondition import checked_motion
        return checked_motion(self, "move_to", xyz, dict(kwargs, gripper=gripper))

    def checked_move_pose(self, xyz: list[float], **kwargs: Any) -> MovePose:
        """Optional checked approach; identical native move_pose and limits.

        Use only if subsequent actions depend on reaching the requested position.
        MotionNotReached stops this cell on an unmet position condition; the robot
        stays where execution stopped. Native episode ends take priority. No retry
        or extra observation is added. For contact/probing/retreat/recovery use
        original move_pose and inspect its result. Reached checks position only,
        not orientation. All kwargs pass unchanged; see move_pose for arguments.
        """
        from .postcondition import checked_motion
        return checked_motion(self, "move_pose", xyz, kwargs)

'''
p.write_text(old.replace(marker,marker+'\n'+methods));diff=''.join(difflib.unified_diff(old.splitlines(True),p.read_text().splitlines(True),fromfile='B/src/pyrualean/libero.py',tofile='C/src/pyrualean/libero.py'));(R/'candidate.diff').write_text(diff+'\nNEW FILE postcondition.py\n'+helper)
manifest={'baseline':str(BASE),'pilot_root':str(ROOT),'source':str(SRC),'changed_files':['pyrualean/libero.py','pyrualean/postcondition.py'],'intervention':'Optional checked approach methods + model-facing API docs; originals unchanged','source_hashes':{str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in package.rglob('*') if q.is_file()},'baseline_not_modified':True};(R/'candidate-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print('Candidate prepared',len(manifest['source_hashes']),'files')
