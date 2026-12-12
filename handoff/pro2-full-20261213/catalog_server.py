"""Local, manifest-bound candidate server for expanded geometry qualification."""
import argparse
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import uvicorn
from libero_remote.server import session_manager
from libero_remote.server.app import create_app
from libero_remote.server.settings import Settings
from libero_remote.worker import process

from experiments.pyrua_reproduction.pro2_bridge.environment import DualResolutionAdapter


class CatalogDualAdapter(DualResolutionAdapter):
    # The service TaskManifest validates the exact suite/task/case/BDDL before creation.
    supported_cases = {'BASE'} | {'S%02d' % i for i in range(1,23)} | {'D%02d' % i for i in range(1,22)}


def worker_entry(connection):
    with patch.object(process, 'create_environment_adapter', lambda backend: CatalogDualAdapter()):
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
