"""Live HTTP without models. Verify the native RGB-D interface after relocation."""
import argparse
import os
import numpy as np
from experiments.pyrua_reproduction.pro2_bridge.dynamic_1024 import AuditedRemote
from experiments.pyrua_reproduction.pro2_bridge.sensor import CAMERAS,back_project,camera_frame

p=argparse.ArgumentParser()
p.add_argument('--suite',default='libero_object')
p.add_argument('--task',type=int,default=1)
p.add_argument('--seed',type=int,default=144)
p.add_argument('--init',type=int,default=2)
a=p.parse_args()
for case in ('BASE','D07','D10'):
    remote=AuditedRemote(os.environ['PYRUA_PRO2_URL'])
    try:
        obs,info=remote.reset(suite=a.suite,task_id=a.task,seed=a.seed,init_state_id=a.init,
            variant=case,control_mode='relative',camera_height=1024,camera_width=1024)
        fingerprint=remote.reply['environment_reproducibility']['initial_state_fingerprint']
        obs,_,done,truncated,_=remote.step(np.array([0,0,0,0,0,0,-1],np.float32))
        assert not (done or truncated)
        for cam in CAMERAS:
            for size in (256,1024):
                rgb, depth,meta=camera_frame(obs,cam,policy=size==256)
                assert rgb.shape==(size,size,3) and depth.shape[:2]==(size,size)
                assert np.isfinite(back_project(obs,cam, size//3,size//2,policy=size==256)).all()
        print(case,fingerprint)
    finally:
        remote.close_transport()
