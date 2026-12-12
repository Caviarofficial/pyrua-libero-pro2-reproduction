#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mode="${1:?Use preflight, server-smoke, queue-preview, qualify, probe, or run}"
shift
source "$here/env.sh"
# Keep the hashed original config untouched. Write host-specific copies.
runtime_cfg="${PRO2_CONFIG_DIR:-$RUNTIME_ROOT/local-config}"
mkdir -p "$runtime_cfg/official" "$runtime_cfg/legacy"
"$PYRUA_PYTHON" - "$runtime_cfg" "$PRO2_INSTALL" "$LIBERO_PRO_ASSET_PATH" <<'PY'
import sys
from pathlib import Path
import json
cfg,pro,assets=map(Path,sys.argv[1:])
official=pro/'simulator-source/libero/libero'
entries={
 'official':dict(assets=official/'assets', bddl_files=pro/'service-source/assets/bddl/libero-pro2.0-1680-v1',
                 benchmark_root=official, datasets=official.parent/'datasets',init_states=official/'init_files'),
 'legacy':dict(assets=assets,bddl_files=assets.parent/'bddl_files',benchmark_root=assets.parent,
               datasets=assets.parent.parent/'datasets',init_states=assets.parent/'init_files'),
}
for k,values in entries.items():
 (cfg/k/'config.yaml').write_text(''.join(f'{key}: {json.dumps(str(value))}\n' for key,value in values.items()))
PY
export LIBERO_CONFIG_PATH="$runtime_cfg/legacy"
export LIBERO_PRO_ROOT="$PRO2_INSTALL/simulator-source"
export LIBERO_REMOTE_TASK_MANIFEST="$PRO2_INSTALL/service-source/assets/task_manifest.json"
export LIBERO_REMOTE_BDDL_ROOT="$PRO2_INSTALL/service-source/assets/bddl/libero-pro2.0-1680-v1"
export LIBERO_REMOTE_AUTHENTICATION_REQUIRED=false LIBERO_REMOTE_ALLOW_DIRECT_SESSIONS=true
export LIBERO_REMOTE_BACKEND=libero
export LIBERO_REMOTE_WORKER_TIMEOUT_SECONDS="${PRO2_WORKER_TIMEOUT_S:-105}"
unset LIBERO_REMOTE_API_KEY_HASHES LIBERO_REMOTE_RESULT_SIGNING_KEY
"$PYRUA_PYTHON" - "$here" "$PRO2_INSTALL/service-source/assets" <<'PYVERIFY'
import hashlib
import json
import sys
from pathlib import Path
here, assets = map(Path, sys.argv[1:])
plan = json.loads((here / '全清单6752.json').read_text())
for filename, key in (('task_manifest.json', 'task_manifest_sha256'), ('benchmark_split_v1.json', 'split_sha256')):
    content = (assets / filename).read_bytes().replace(b'\r\n', b'\n').replace(b'\r', b'\n')
    if hashlib.sha256(content).hexdigest() != plan[key]:
        raise SystemExit(f'Official release entry differs: {filename}')
PYVERIFY
official_pythonpath="$handoff_root:$here:$PRO2_INSTALL/service-source:$PRO2_INSTALL/simulator-source"
cd "$handoff_root"
case "$mode" in
    preflight)
        "$PYRUA_PYTHON" "$here/preflight.py"
        ;;
    probe)
        PYTHONPATH="$official_pythonpath" LIBERO_CONFIG_PATH="$runtime_cfg/official" \
            "$PRO2_PYTHON" "$here/probe_case.py" "$@"
        ;;
    qualify)
        PYTHONPATH="$official_pythonpath" LIBERO_CONFIG_PATH="$runtime_cfg/official" \
            "$PRO2_PYTHON" "$here/qualify.py" "$@"
        ;;
    server-smoke|queue-preview|run)
        "$PYRUA_PYTHON" "$here/preflight.py"
        service_out="$(mktemp -d "${PRO2_RUN_ROOT:-/tmp}/pyrua-catalog.XXXXXX")"
        mkdir -p "$service_out"
        echo "Official service log: $service_out/server.log"
        port="$("$PYRUA_PYTHON" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')"
        export PYRUA_PRO2_URL="http://127.0.0.1:$port"
        PYTHONPATH="$official_pythonpath" LIBERO_CONFIG_PATH="$runtime_cfg/official" \
            "$PRO2_PYTHON" "$here/catalog_server.py" --port "$port" --output "$service_out/server" >"$service_out/server.log" 2>&1 &
        server_pid=$!
        auth_tmp=''
        cleanup() {
            kill "$server_pid" 2>/dev/null || true
            wait "$server_pid" 2>/dev/null || true
            if [[ -n "$auth_tmp" ]]; then
                rm -f -- "$auth_tmp/auth.json"
                rmdir -- "$auth_tmp"
            fi
        }
        trap cleanup EXIT
        for i in $(seq 1 "${PRO2_SERVER_START_TIMEOUT_S:-180}"); do
            if curl -fsS "$PYRUA_PRO2_URL/v1/tasks" -o "$service_out/catalog.json" 2>/dev/null; then break; fi
            kill -0 "$server_pid"
            sleep 1
        done
        if [[ ! -s "$service_out/catalog.json" ]]; then
            echo "Official service startup timed out. See $service_out/server.log" >&2
            exit 1
        fi
        if [[ "$mode" == server-smoke ]]; then
            "$PYRUA_PYTHON" "$here/server_smoke.py" "$@"
        elif [[ "$mode" == queue-preview ]]; then
            "$PYRUA_PYTHON" "$here/run_queue.py" --dry-run "$@"
        else
            test -r "$LOCAL_CODEX_AUTH"
            mkdir -m 700 /tmp/pyrua-execution-codex-home
            auth_tmp=/tmp/pyrua-execution-codex-home
            ln -s -- "$LOCAL_CODEX_AUTH" "$auth_tmp/auth.json"
            "$PYRUA_PYTHON" "$here/run_queue.py" "$@"
        fi
        ;;
    *) exit 2 ;;
esac
