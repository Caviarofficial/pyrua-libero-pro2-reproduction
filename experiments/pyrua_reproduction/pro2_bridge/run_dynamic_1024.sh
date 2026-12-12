#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/pyrua_reproduction/v2/environment.sh
study_python="$PYRUA_PYTHON"
study_path="$PYTHONPATH"
bundle_root="${PYRUA_PRO2_BUNDLE_ROOT:-$(dirname "$PYRUA_STUDY_ROOT")/third-benchmarks/LIBERO-Pro2.0}"
bundle="$bundle_root/install/LIBERO-Pro-evaluation"
output="${1:?Specify a new output directory}"
mkdir "$output"
set -a
source "$bundle/server.env"
set +a
export PYTHONHASHSEED=0 LIBERO_REMOTE_AUTHENTICATION_REQUIRED=false
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
for mode in rgb rgbd; do
  port="$(python -c 'import socket; s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')"
  flags=()
  if [[ "$mode" == rgb ]]; then flags+=(--rgb); rgb_port="$port"; else rgbd_port="$port"; fi
  PYTHONPATH="$bundle/service-source:$bundle/simulator-source" "$bundle_root/envs/libero-pro/bin/python" \
    -m experiments.pyrua_reproduction.pro2_bridge.server --port "$port" --output "$output/server-$mode" "${flags[@]}" > "$output/server-$mode.log" 2>&1 &
  pid=$!
  pids+=("$pid")
  for i in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:$port/v1/tasks" -o /dev/null 2>/dev/null; then break; fi
    kill -0 "$pid"
    sleep 1
  done
  curl -fsS "http://127.0.0.1:$port/v1/tasks" -o /dev/null
done
PYTHONPATH="$study_path:$bundle/service-source" "$study_python" -m experiments.pyrua_reproduction.pro2_bridge.dynamic_1024 \
  "http://127.0.0.1:$rgb_port" "http://127.0.0.1:$rgbd_port" "$output/trace.json"
