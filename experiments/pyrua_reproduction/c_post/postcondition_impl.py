"""Optional position postcondition. Native actions are never replaced or retried."""
import json
import os
import time
from pathlib import Path

class MotionNotReached(RuntimeError):
    """A requested checked approach moved physically but did not reach position."""

def _record(data):
    target=os.environ.get('PYRUA_POST_AUDIT')
    if target:
        with Path(target).open('a') as stream:
            stream.write(json.dumps({'unix':time.time(),**data},default=str)+'\n')

def checked_motion(robot, method, xyz, kwargs):
    _record({'event':'invoked','method':method,'target_xyz':xyz,'kwargs':kwargs})
    # No catch: preserve native argument/service errors and EpisodeFinished.
    result=getattr(robot,method)(xyz,**kwargs)
    data={'method':method,'target_xyz':xyz,'final_eef_pos':result.final_eef_pos,
          'final_dist_m':result.final_dist_m,'tol':kwargs.get('tol',0.012),
          'reached':result.reached,'terminated':result.terminated,
          'truncated':result.truncated,'steps_used':result.steps_used,
          'gripper_command':kwargs.get('gripper',-1.0)}
    if result.terminated or result.truncated:
        _record({'event':'native_end',**data})
        return result
    if result.reached:
        _record({'event':'reached',**data})
        return result
    _record({'event':'interrupted',**data})
    raise MotionNotReached(json.dumps({**data,'physical_changes_retained':True,
         'instruction':'Checked approach position not reached. Remaining cell statements were not executed. Re-observe or replan; use native motion for intentional contact/recovery.'},default=str))
