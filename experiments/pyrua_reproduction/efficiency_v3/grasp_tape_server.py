"""Serve official Pro2.0 RGB-D with read-only object and contact telemetry."""
import argparse
import multiprocessing
from pathlib import Path
from unittest.mock import patch

from libero_remote.server import session_manager
from libero_remote.server.app import create_app
from libero_remote.server.settings import Settings
from libero_remote.worker import process
import numpy as np
import uvicorn

from ..pro2_bridge.environment import SharedPrefixAdapter


class GraspAuditAdapter(SharedPrefixAdapter):
    def _extend(self, result):
        result = super()._extend(result)
        env = self._env.env
        sim = env.sim
        data = sim.data._data
        eef = np.asarray(sim.data.site_xpos[env.robots[0].eef_site_id])
        bodies = env.obj_body_id
        targets = {}
        for name in ('tomato_sauce_1', 'alphabet_soup_1', 'butter_1', 'cream_cheese_1'):
            if name not in bodies:
                continue
            body = bodies[name]
            pos = np.asarray(sim.data.body_xpos[body])
            object_geoms = set(env.objects_dict[name].contact_geoms)
            others = set()
            for index in range(data.ncon):
                contact = data.contact[index]
                left = sim.model.geom_id2name(contact.geom1)
                right = sim.model.geom_id2name(contact.geom2)
                if left in object_geoms and right not in object_geoms:
                    others.add(right or f'geom_{contact.geom2}')
                if right in object_geoms and left not in object_geoms:
                    others.add(left or f'geom_{contact.geom1}')
            targets[name] = {'xyz': pos.tolist(), 'quat_wxyz': data.xquat[body].tolist(),
                             'relative_to_eef': (pos - eef).tolist(), 'contacts': sorted(others)}
        result['sensor_audit'] = {**result['sensor_audit'], 'grasp_objects': targets}
        return result


def worker_entry(connection):
    with patch.object(process, 'create_environment_adapter', lambda _: GraspAuditAdapter()):
        process._worker_main(connection, 'libero')


class GraspAuditWorker(process.EnvWorker):
    @classmethod
    def start(cls, backend, timeout_seconds):
        ctx = multiprocessing.get_context('spawn')
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=worker_entry, args=(child,), daemon=True)
        worker.start()
        child.close()
        return cls(worker, parent, timeout_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    session_manager.EnvWorker = GraspAuditWorker
    settings = Settings(environment_backend='libero', max_sessions=1,
                        scheduler_db_path=str(args.output / 'scheduler.sqlite3'))
    uvicorn.run(create_app(settings), host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
