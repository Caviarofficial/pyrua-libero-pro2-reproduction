#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
root="$PWD"
bundle="${1:?Provide the installed LIBERO-Pro2.0 bundle path}"
output="${2:?Provide a new output directory}"
mkdir "$output"
output="$(realpath "$output")"
service="$bundle/install/LIBERO-Pro-evaluation"
set -a
source "$service/server.env"
set +a
export LIBERO_REMOTE_AUTHENTICATION_REQUIRED=false
export LIBERO_REMOTE_SCHEDULER_DB_PATH="$output/import-scheduler.sqlite"
export LIBERO_REMOTE_TASK_MANIFEST="$service/service-source/assets/task_manifest.json"
export LIBERO_REMOTE_BDDL_ROOT="$service/service-source/assets/bddl/libero-pro2.0-1680-v1"
config_source="${3:?Provide a verified LIBERO config.yaml}"
test -s "$config_source"
mkdir "$output/libero-config"
cp -- "$config_source" "$output/libero-config/config.yaml"
export LIBERO_CONFIG_PATH="$output/libero-config"
export LIBERO_PRO_ROOT="$service/simulator-source"
export PYTHONDONTWRITEBYTECODE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
export PYTHONPATH="$service/service-source:$service/simulator-source:$root"
python="$bundle/envs/libero-pro/bin/python"
"$python" -m experiments.pyrua_reproduction.pro2_bridge.server --port "$port" --output "$output/server" --dual-resolution > "$output/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for i in $(seq 1 30); do
    if curl -fsS --max-time 1 "http://127.0.0.1:$port/v1/health" -o "$output/health.json" 2>/dev/null; then break; fi
    kill -0 "$pid"
    sleep 1
done
if [[ "${8:-}" == --full-play || "${8:-}" == --prefix-play || "${8:-}" == --vision-play || "${8:-}" == --parallel-play || "${8:-}" == --vision-fallback-play || "${8:-}" == --finish-pair-play ]]; then
    export PYTHONPATH="$4:$PYTHONPATH"
    extra=()
    if [[ "${8:-}" == --prefix-play ]]; then extra+=(--inspect-prefix); fi
    if [[ "${8:-}" == --vision-play ]]; then extra+=(--shadow-prefetch); fi
    if [[ "${8:-}" == --parallel-play ]]; then extra+=(--parallel-terminal); fi
    if [[ "${8:-}" == --vision-fallback-play ]]; then extra+=(--vision-fallback); fi
    if [[ "${8:-}" == --finish-pair-play ]]; then extra+=(--finish-pair); fi
    if [[ -n "${9:-}" ]]; then extra+=(--prefix-proof "$9"); fi
    if [[ -n "${10:-}" ]]; then extra+=(--task "${10}"); fi
    "$5" -m experiments.pyrua_reproduction.efficiency_v3.probe_play --server "http://127.0.0.1:$port" --output "$output/play" --codex "$7" "${extra[@]}"
elif [[ $# -ge 5 ]]; then
    export PYTHONPATH="$4:$PYTHONPATH"
    extra=()
    if [[ $# -ge 6 && -n "$6" ]]; then extra+=(--success-fixture "$6"); fi
    if [[ $# -ge 7 ]]; then extra+=(--frozen-cli "$7"); fi
    if [[ "${8:-}" == --tools-only ]]; then extra+=(--tools-only); fi
    "$5" -m experiments.pyrua_reproduction.efficiency_v3.probe_chain --server "http://127.0.0.1:$port" --output "$output/chain" "${extra[@]}"
else
    "$python" -m experiments.pyrua_reproduction.efficiency_v3.probe_pro2 --server "http://127.0.0.1:$port" --output "$output/pro2-terminal-probe.json"
fi
