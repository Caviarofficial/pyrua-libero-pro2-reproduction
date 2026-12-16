"""Local, manifest-bound candidate server for expanded geometry qualification."""
import argparse
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import uvicorn
from libero_remote.server import session_manager
from libero_remote.server.app import create_app
from libero_remote.server.settings import Settings
from libero_remote.worker import process

from experiments.pyrua_reproduction.pro2_bridge.environment import DualResolutionAdapter, SharedPrefixAdapter
from motion_audit import add_motion_evidence


class CatalogDualAdapter(DualResolutionAdapter):
    # The service TaskManifest validates the exact suite/task/case/BDDL before creation.
    supported_cases = {'BASE'} | {'S%02d' % i for i in range(1,23)} | {'D%02d' % i for i in range(1,22)}


class RecordGripperCommand:
    def step(self, action):
        reply = super().step(action)
        reply['sensor_audit']['motion']['gripper_command'] = float(action[6])
        return reply


class MotionAuditAdapter(RecordGripperCommand, CatalogDualAdapter):
    def _extend(self, result):
        return add_motion_evidence(self._env.env, super()._extend(result))


class ActionAuditAdapter(MotionAuditAdapter):
    def create(self, spec):
        reply = super().create(spec)
        runtime = self._env.env.perturbation_runtime
        transform = runtime.transform_action

        def observe(action, step):
            requested = np.asarray(action).tolist()
            effective = transform(action, step)
            self.action_audit = {
                'step': step, 'requested': requested, 'effective': np.asarray(effective).tolist(),
            }
            return effective

        runtime.transform_action = observe
        return reply

    def step(self, action):
        self.action_audit = None
        reply = super().step(action)
        if self.action_audit is not None:
            reply['sensor_audit']['action_transform'] = self.action_audit
        return reply


class DiagnosticPrefixAdapter(RecordGripperCommand, SharedPrefixAdapter):
    def _extend(self, result):
        result = add_motion_evidence(self._env.env, super()._extend(result))
        data = self._env.env.sim.data._data
        result['sensor_audit']['physical_prefix_values'] = {
            key: np.asarray(getattr(data, key)).tolist()
            for key in ('qpos', 'qvel', 'act', 'ctrl', 'qacc_warmstart', 'qfrc_applied', 'xfrc_applied')
        }
        return result


def worker_entry(connection):
    if os.environ.get('PYRUA_PRO2_PREFIX_AUDIT') == '1':
        adapter = DiagnosticPrefixAdapter
    elif os.environ.get('PYRUA_PRO2_ACTION_AUDIT') == '1':
        adapter = ActionAuditAdapter
    elif os.environ.get('PYRUA_PRO2_MOTION_AUDIT') == '1':
        adapter = MotionAuditAdapter
    else:
        adapter = CatalogDualAdapter
    with patch.object(process, 'create_environment_adapter', lambda backend: adapter()):
        process._worker_main(connection, 'libero')


class CandidateWorker(process.EnvWorker):
    @classmethod
    def start(cls, backend, timeout_seconds):
        ctx = multiprocessing.get_context('spawn')
        parent,child = ctx.Pipe()
        worker = ctx.Process(target=worker_entry,args=(child,),daemon=True)
        worker.start()
        child.close()
        return cls(worker,parent,timeout_seconds)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    session_manager.EnvWorker=CandidateWorker
    settings=Settings(environment_backend='libero',max_sessions=1,
                      scheduler_db_path=str(a.output.resolve()/'scheduler.sqlite3'))
    uvicorn.run(create_app(settings),host='127.0.0.1',port=a.port)
