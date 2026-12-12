"""Start detached, logged inference services between episodes only."""
import json
import os
import subprocess
import time
from pathlib import Path
from rpent.utils.rpc.http_rpc import HttpRpcClient

root = Path(os.environ['PYRUA_FORMAL_ROOT'])
here = Path(__file__).resolve().parent
folder = root / 'durable-services'
folder.mkdir(exist_ok=False)
# This handoff is allowed only when no acceptance/batch episode is active.
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try: argv = path.read_bytes().decode().split('\0')
    except (OSError, UnicodeError): continue
    if len(argv) > 2 and Path(argv[1]).name == 'formal_runtime.py':
        raise RuntimeError('Do not replace inference services during an episode')
old = {}
for name, port in [('vla', 19785), ('sam3', 19786)]:
    client = HttpRpcClient(f'http://127.0.0.1:{port}')
    old[name] = client.call('shutdown', timeout_s=30)
# Wait until both ports are closed before binding the replacements.
import socket
for port in [19785, 19786]:
    deadline = time.monotonic() + 60
    while True:
        with socket.socket() as sock:
            closed = sock.connect_ex(('127.0.0.1', port)) != 0
        if closed: break
        if time.monotonic() > deadline: raise RuntimeError('Old service did not stop')
        time.sleep(0.5)
commands = {
    'vla': [os.environ['PYRUA_PYTHON'], str(here / 'seeded_vla_server.py'), '--port', '19785'],
    'sam3': [os.environ['PYRUA_PYTHON'], str(Path(os.environ['RPENT_ROOT']) / 'rpent/robots/components/sam3_server.py'), '--transport', 'http', '--host', '127.0.0.1', '--port', '19786'],
}
processes = {}
for name, command in commands.items():
    with (folder / (name + '.log')).open('wb') as log:
        process = subprocess.Popen(command, cwd=here, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    processes[name] = process
owner = {'old_service_shutdown': old, 'pid': {name: p.pid for name, p in processes.items()}, 'commands': commands, 'started_unix': time.time(), 'ownership': 'Detached process sessions, stdin=/dev/null; no chat or PTY dependency'}
(folder / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
for name, port in [('vla', 19785), ('sam3', 19786)]:
    deadline = time.monotonic() + 180
    while True:
        if processes[name].poll() is not None: raise RuntimeError(name + ' startup failed')
        try:
            health = HttpRpcClient(f'http://127.0.0.1:{port}').call('healthz', timeout_s=2)
            if health.get('status') == 'ok': break
        except Exception: pass
        if time.monotonic() > deadline: raise RuntimeError(name + ' not ready')
        time.sleep(1)
owner['ready_unix'] = time.time()
(folder / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
print(json.dumps(owner), flush=True)
