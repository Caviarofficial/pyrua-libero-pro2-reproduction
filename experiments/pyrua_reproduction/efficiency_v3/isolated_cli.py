#!/usr/bin/python3
"""Start the frozen CLI with identical virtual paths and independent host files."""
import json
import os
from pathlib import Path
import sys


VIRTUAL = Path('/tmp/pyrua-v3-session')
ROOT = Path(__file__).resolve().parents[1]
CLI = Path(os.environ.get('PYRUA_TP_CODEX_ENTRY', ROOT / 'runtime-codex-0155/node_modules/.bin/codex'))
CLI_ROOT = Path(os.environ.get('PYRUA_TP_CODEX_ROOT', CLI.parents[2]))
NODE = Path(os.environ.get('PYRUA_TP_NODE', '/home/caviar/.local/opt/nodejs/node-v24.22.0-linux-x64/bin/node'))


def mount_args(args, home, spec):
    cwd = Path(spec['cwd']).resolve()
    if cwd not in {Path(value).resolve() for value in spec['writable']}:
        raise ValueError('Workspace is not an explicitly writable owned directory')
    if not cwd.is_dir() or not home.is_dir():
        raise ValueError('Missing owned workspace or home')
    mounts = [
        '--ro-bind', str(CLI_ROOT), str(CLI_ROOT),
        '--ro-bind', str(NODE.parent.parent), str(NODE.parent.parent),
        '--bind', str(home), str(VIRTUAL / 'codex'),
        '--bind', str(cwd), str(VIRTUAL / 'workspace'),
        '--dir', str(VIRTUAL / 'home'),
    ]
    for value in spec['read_only']:
        path = Path(value).resolve(strict=True)
        mounts.extend(('--ro-bind', str(path), str(path)))
    images = 0
    argv = args.copy()
    for index, arg in enumerate(args[:-1]):
        value = args[index + 1]
        if arg in {'-C', '--cd'}:
            if Path(value).resolve() != cwd:
                raise ValueError('CLI requested a different working directory')
            argv[index + 1] = str(VIRTUAL / 'workspace')
        elif arg in {'-i', '--image'}:
            destinations = []
            for source in value.split(','):
                path = Path(source).resolve(strict=True)
                if not path.is_file() or not path.is_relative_to(cwd.parent):
                    raise ValueError('Expected a single initial image owned by the episode')
                images += 1
                dest = VIRTUAL / f'image-{images}{path.suffix}'
                mounts.extend(('--ro-bind', str(path), str(dest)))
                destinations.append(str(dest))
            argv[index + 1] = ','.join(destinations)
        elif arg in {'-o', '--output-last-message'}:
            path = Path(value).resolve()
            if path.parent != cwd.parent:
                raise ValueError('Last-message path must belong to the episode')
            path.touch(exist_ok=True)
            dest = VIRTUAL / 'last_message.md'
            mounts.extend(('--bind', str(path), str(dest)))
            argv[index + 1] = str(dest)
    return mounts, argv


def main():
    args = sys.argv[1:]
    if args in [['--version'], ['-V']]:
        os.execv(str(NODE), [str(NODE), str(CLI), *args])
    home = Path(os.environ['CODEX_HOME']).resolve()
    spec = json.loads((home / 'isolation.json').read_text())
    resolver = Path('/etc/resolv.conf').resolve()
    if resolver.is_relative_to('/run') and resolver.is_file() and str(resolver) not in spec['read_only']:
        spec['read_only'].append(str(resolver))
    mounts, argv = mount_args(args, home, spec)
    cmd = [
        '/usr/bin/bwrap', '--die-with-parent', '--unshare-pid', '--unshare-ipc',
        '--ro-bind', '/', '/', '--tmpfs', '/home', '--tmpfs', '/media',
        '--tmpfs', '/tmp', '--tmpfs', '/run', '--proc', '/proc', '--dev', '/dev',
        *mounts, '--setenv', 'HOME', str(VIRTUAL / 'home'),
        '--setenv', 'CODEX_HOME', str(VIRTUAL / 'codex'), '--chdir', str(VIRTUAL / 'workspace'),
        '--', str(NODE), str(CLI), *argv,
    ]
    for key in ('PYRUA_TP_NODE', 'PYRUA_TP_CODEX_ROOT', 'PYRUA_TP_CODEX_ENTRY'):
        os.environ.pop(key, None)
    os.execv(cmd[0], cmd)


if __name__ == '__main__':
    main()
