"""Start the official local HTTP service with the opt-in sensor worker."""
import argparse
from pathlib import Path

import uvicorn
from libero_remote.server import session_manager
from libero_remote.server.app import create_app
from libero_remote.server.settings import Settings

from .session import LocalSensorWorker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--shared-prefix', action='store_true')
    modes.add_argument('--dual-resolution', action='store_true')
    modes.add_argument('--rgb', action='store_true', help='Use the official RGB adapter with event auditing')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    selected = 'rgbd'
    if args.rgb:
        selected = 'rgb-audit'
    elif args.dual_resolution:
        selected = 'dual-rgbd'
    elif args.shared_prefix:
        selected = 'prefix-rgbd'

    class RGBDWorker(LocalSensorWorker):
        @classmethod
        def start(cls, backend, timeout_seconds):
            return super().start(selected, timeout_seconds)

    session_manager.EnvWorker = RGBDWorker
    settings = Settings(environment_backend='libero', max_sessions=1,
                        scheduler_db_path=str(args.output.resolve() / 'scheduler.sqlite3'))
    uvicorn.run(create_app(settings), host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
