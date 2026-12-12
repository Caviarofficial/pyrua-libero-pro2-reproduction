"""Opt-in worker for the local RGB-D extension through the official session manager."""
import multiprocessing
from unittest.mock import patch

from libero_remote.environment.libero import LiberoEnvironmentAdapter
from libero_remote.server import session_manager
from libero_remote.worker import process

from .environment import DualResolutionAdapter, RGBDAdapter, SharedPrefixAdapter


class AuditedRGBAdapter(LiberoEnvironmentAdapter):
    def step(self, action):
        result = super().step(action)
        result['sensor_audit'] = self._env.env.perturbation_runtime.diagnostics()
        return result


def _entry(connection, backend):
    adapter = {'rgb-audit': AuditedRGBAdapter, 'rgbd': RGBDAdapter,
               'dual-rgbd': DualResolutionAdapter, 'prefix-rgbd': SharedPrefixAdapter}[backend]
    with patch.object(process, 'create_environment_adapter', lambda _: adapter()):
        process._worker_main(connection, 'libero')


class LocalSensorWorker(process.EnvWorker):
    @classmethod
    def start(cls, backend, timeout_seconds):
        if backend not in {'rgb-audit', 'rgbd', 'dual-rgbd', 'prefix-rgbd'}:
            return process.EnvWorker.start(backend, timeout_seconds)
        ctx = multiprocessing.get_context('spawn')
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=_entry, args=(child, backend), daemon=True)
        worker.start()
        child.close()
        return cls(worker, parent, timeout_seconds)


async def create_session(manager, spec):
    with patch.object(session_manager, 'EnvWorker', LocalSensorWorker):
        return await manager.create(spec)
