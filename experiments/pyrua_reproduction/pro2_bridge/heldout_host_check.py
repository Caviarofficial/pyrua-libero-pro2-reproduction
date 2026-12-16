"""Read captured Pro2.0 packets through the frozen RPent/PyRUA interfaces."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from robots.libero.tools import dump_state
from rpent.memory import MemoryManager

from .client import LiberoEnv
from .host import build_robot
from .sensor import CAMERAS, back_project, camera_frame


class ReadOnlyPackets:
    def __init__(self, packet):
        self.initial = packet

    def reset(self, **spec):
        return self.initial, {'language_instruction': 'Model-free geometry acceptance'}

    def close_transport(self):
        pass


def check(files, temp, extra_pixels=None):
    def load(file):
        with np.load(file) as packet:
            return dict(packet)

    env = LiberoEnv(ReadOnlyPackets(load(files[0])), native_policy_inputs=True)
    robot, toolkit = build_robot(env, temp/'artifacts',
        memory=MemoryManager(root=temp/'memory', memory_access='read_only'))
    result = []
    try:
        for file in files:
            obs=load(file)
            env.observation=obs
            dump_state(toolkit.primitives,toolkit.state)
            error=0.
            checked=0
            for cam in CAMERAS:
                for n,res in ((256,'low'),(1024,'high')):
                    policy=n==256
                    rgb, depth, meta=camera_frame(obs,cam,policy=policy)
                    assert np.array_equal(robot.image(cam,resolution=res),rgb)
                    if policy:
                        saved=robot.camera_meta(cam)
                        assert saved['frame_step']==meta['frame_step']
                        assert np.allclose(saved['intrinsic_K'],meta['intrinsic_K'])
                        assert np.allclose(saved['extrinsic_cam2world'],meta['extrinsic_cam2world'])
                        actual_depth=toolkit.state.load(f'{cam}_depth.npz')
                        near,far=meta['depth_near'],meta['depth_far']
                        z=near/(1-depth[:,:,0].astype(np.float32)*(1-near/far))
                        assert np.array_equal(z,actual_depth), (file,cam,'frozen metric depth')
                    points = [(n//2,n//2),(int(n*.30),int(n*.45)),(int(n*.68),int(n*.57))]
                    if extra_pixels:
                        point = extra_pixels.get(file.name, {}).get(f'{cam}/{n}')
                        if point is not None:
                            points.append(point)
                    for row,col in points:
                        ref=back_project(obs,cam,row,col,policy=policy)
                        actual=robot.back_project(row,col,camera=cam,resolution=res)
                        assert actual.image_size==(n,n)
                        diff=float(np.max(np.abs(ref-actual.world_xyz)))
                        assert diff < .003,(file,cam,n,row,col,diff)
                        error=max(error,diff)
                        checked+=1
            result.append(dict(snapshot=file.name,checked_points=checked,max_component_error_m=error))
    finally:
        toolkit.close()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('traces',type=Path)
    parser.add_argument('snapshots',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=json.loads(args.output.read_text()) if args.output.exists() else {}
    for source in sorted(args.traces.glob('libero_*-t*-s*.json')):
        trace=json.loads(source.read_text())
        if not trace['passed']:
            continue
        key=source.stem
        if out.get(key,{}).get('passed'):
            continue
        files=[args.snapshots/key/f'{case}-{step:03}.npz'
               for case,run in trace['runs'].items() for step in run['captures']]
        try:
            with TemporaryDirectory(prefix='pyrua-heldout-host-') as scratch:
                points=check(files,Path(scratch))
            out[key]={'passed':True,'snapshots':points}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            out[key]={'passed':False,'error':repr(exc)}
        print(key,out[key]['passed'],flush=True)
        args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
