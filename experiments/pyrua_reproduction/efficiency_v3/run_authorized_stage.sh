#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
workspace="$PWD"
mount_root="${1:?Provide the relocated data mount root}"
config="${2:?Provide a verified LIBERO config.yaml}"
run_root="$(realpath -m "${3:?Provide a run directory}")"
plan="$(realpath "${4:?Provide a registered batch plan}")"
approval="$(realpath "${5:?Provide the approved batch authorization}")"
shift 5
test -f "$approval" || { printf '%s\n' 'A batch authorization file is required.' >&2; exit 2; }
test -s /tmp/pyrua-execution-codex-home/auth.json || {
    printf '%s\n' 'The isolated CLI authentication file is missing.' >&2
    exit 2
}
work="$(mktemp -d /tmp/pyrua-v3-stage.XXXXXXXX)"
server_pid=""
cleanup_v3_stage() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    unlink "$work/packages/uvicorn" 2>/dev/null || true
    unlink "$work/packages/uvicorn-0.54.0.dist-info" 2>/dev/null || true
    rmdir "$work/packages" "$work" 2>/dev/null || true
}
trap cleanup_v3_stage EXIT
source "$workspace/experiments/pyrua_reproduction/efficiency_v3/environment.sh"
configure_v3_environment "$workspace" "$mount_root" "$config" "$work/packages"
# Check the authorization before starting any simulator or inference daemon.
server_mode="$("$PYRUA_PYTHON" - "$plan" "$approval" "$run_root" <<'PY'
from pathlib import Path
import sys

from experiments.pyrua_reproduction.efficiency_v3.supervisor import load_grant, validate_manifest
plan, approval, output = (Path(value) for value in sys.argv[1:])
manifest = validate_manifest(plan)
load_grant(approval, plan, manifest, output)
print('catalog' if any(job['slot']['variant'] not in {'BASE', 'D07', 'D10'}
                       for job in manifest['jobs']) else 'standard')
PY
)"
if [[ "$server_mode" == catalog ]]; then
    export PYRUA_V3_CATALOG_SERVER="$workspace/handoff/pro2-full-20261213/catalog_server.py"
fi
mkdir -p "$run_root"
runtime="$(mktemp -d "$run_root/official-runtime.XXXXXXXX")"
export PYRUA_V3_MODEL_PREFLIGHT="$runtime/model-environment.json"
"$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.model_preflight --output "$PYRUA_V3_MODEL_PREFLIGHT"
bundle="$mount_root/agentic robot/third-benchmarks/LIBERO-Pro2.0"
service="$bundle/install/LIBERO-Pro-evaluation"
port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
export PYRUA_PRO2_URL="http://127.0.0.1:$port"
(
    set -a
    source "$service/server.env"
    set +a
    export LIBERO_REMOTE_AUTHENTICATION_REQUIRED=false
    export LIBERO_REMOTE_SCHEDULER_DB_PATH="$runtime/import-scheduler.sqlite"
    export LIBERO_REMOTE_TASK_MANIFEST="$service/service-source/assets/task_manifest.json"
    export LIBERO_REMOTE_BDDL_ROOT="$service/service-source/assets/bddl/libero-pro2.0-1680-v1"
    export LIBERO_PRO_ROOT="$service/simulator-source"
    export LIBERO_CONFIG_PATH="$(dirname "$config")"
    export PYTHONPATH="$service/service-source:$service/simulator-source:$workspace"
    if [[ "$server_mode" == catalog ]]; then
        unset PYRUA_PRO2_PREFIX_AUDIT PYRUA_PRO2_ACTION_AUDIT PYRUA_PRO2_MOTION_AUDIT
        exec "$bundle/envs/libero-pro/bin/python" "$PYRUA_V3_CATALOG_SERVER" --port "$port" --output "$runtime/server"
    fi
    exec "$bundle/envs/libero-pro/bin/python" -m experiments.pyrua_reproduction.pro2_bridge.server --port "$port" --output "$runtime/server" --dual-resolution
) > "$runtime/server.log" 2>&1 &
server_pid=$!
ready=false
for i in $(seq 1 30); do
    if curl -fsS --max-time 1 "$PYRUA_PRO2_URL/v1/health" -o "$runtime/health.json" 2>/dev/null; then
        ready=true
        break
    fi
    kill -0 "$server_pid"
    sleep 1
done
if [[ "$ready" != true ]]; then
    printf '%s\n' "Official server readiness check failed. See $runtime/server.log" >&2
    exit 1
fi
if [[ "$server_mode" == catalog ]]; then
    "$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.confirm_reset \
        "$PYRUA_PRO2_URL" "$plan" "$runtime/confirmed-resets.json"
fi
"$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.supervisor     --plan "$plan" --root "$run_root" --authorization "$approval" --python "$PYRUA_PYTHON" --baseline-cli "$CODEX_BIN" "$@"
