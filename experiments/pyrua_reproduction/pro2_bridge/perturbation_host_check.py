"""Replay actual 1024 sensor packets through original PyRUA tools, without models."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from robots.libero.tools import dump_state
from rpent.memory import MemoryManager

from .client import LiberoEnv
from .host import build_robot
from .sensor import CAMERAS, back_project, camera_frame


class RecordedFrames:
    def __init__(self, observations):
        self.frames = iter(observations)

    def reset(self, **kwargs):
        obs, language = next(self.frames)
        return obs, {'language_instruction': language}

    def step(self, action):
        obs, language = next(self.frames)
        return obs, 0., False, False, {'language_instruction': language, 'success': False}


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read_side(path, label, indices, directory):
    evidence = []
    with np.load(path) as packet:
        frames = []
        for step in indices:
            prefix = f'{label}_{step}_'
            match = {key[len(prefix):]:packet[key] for key in packet.files if key.startswith(prefix)}
            if match:
                frames.append((step, match, str(match.pop('language'))))
        assert frames
        remote = RecordedFrames((obs, language) for _, obs, language in frames)
        env = LiberoEnv(remote)
        memory = MemoryManager(root=directory/'memory', memory_access='read_only')
        robot, toolkit = build_robot(env, directory/'robot', memory=memory)
        try:
            for index,(step, obs, language) in enumerate(frames):
                if index:
                    toolkit.primitives._step_env([0]*7)
                    dump_state(toolkit.primitives, toolkit.state)
                assert robot.state().task == language
                assert robot.task == language
                cameras = {}
                for camera in CAMERAS:
                    rgb, depth, metadata = camera_frame(obs, camera)
                    image = robot.image(camera)
                    assert image.shape == (1024,1024,3) and np.array_equal(image,rgb)
                    assert depth.shape[:2] == (1024,1024) and np.isfinite(depth).all()
                    world = toolkit.state.load(f'{camera}_world_high.npz')
                    samples = []
                    for row,col in [(512,512),(330,460),(700,570)]:
                        got = robot.back_project(row,col,camera=camera).world_xyz
                        expected = back_project(obs,camera,row,col)
                        error = float(max(abs(expected-got)))
                        assert error <= .005, (step,camera,row,col,error)
                        samples.append({'pixel':[row,col],'xyz':got,'error_m':error})
                    cameras[camera] = {
                        'rgb':digest(rgb),'depth':digest(depth),'world':digest(world),
                        'frame_id':metadata['frame_step'], 'samples':samples,
                    }
                evidence.append({'step':step,'language':robot.task,
                                 'eef': robot.state().eef_pos, 'cameras':cameras})
        finally:
            toolkit.close()
    return evidence


def main(directory, cases):
    for path in sorted(directory.glob('*.npz')):
        case = path.stem
        if cases and case not in cases:
            continue
        record = json.loads(path.with_suffix('.json').read_text())
        report = {}
        try:
            for label in ['case','base']:
                with TemporaryDirectory(prefix='pyrua-pro2-host-check-') as tmp:
                    report[label] = read_side(path,label,record['samples'],Path(tmp))
            report['passed'] = True
        except Exception as exc:
            report.update(passed=False,error=f'{type(exc).__name__}: {exc}')
        path.with_name(case+'-host.json').write_text(json.dumps(report,indent=2)+'\n')
        print(case, report['passed'],report.get('error',''),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('--cases', nargs='+')
    args=p.parse_args()
    main(args.directory,args.cases)
