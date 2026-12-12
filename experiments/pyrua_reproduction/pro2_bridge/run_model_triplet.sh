#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
project_dir="$PWD"
source experiments/pyrua_reproduction/v2/environment.sh
study_python="$PYRUA_PYTHON"
study_path="$PYTHONPATH"
bundle_root="${PYRUA_PRO2_BUNDLE_ROOT:-$(dirname "$PYRUA_STUDY_ROOT")/third-benchmarks/LIBERO-Pro2.0}"
bundle="$bundle_root/install/LIBERO-Pro-evaluation"
output="${1:?Specify a new output directory}"
mkdir -p "$(dirname "$output")"
mkdir "$output"
output="$(realpath "$output")"
set -a
source "$bundle/server.env"
set +a
export PYTHONHASHSEED=0 LIBERO_REMOTE_AUTHENTICATION_REQUIRED=false
port="$("$study_python" -c 'import socket; s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')"
export PYRUA_PRO2_URL="http://127.0.0.1:$port"
PYTHONPATH="$bundle/service-source:$bundle/simulator-source" "$bundle_root/envs/libero-pro/bin/python" \
  -m experiments.pyrua_reproduction.pro2_bridge.server --port "$port" --output "$output/server" > "$output/server.log" 2>&1 &
pid=$!
cleanup() {
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
for i in $(seq 1 30); do
  if curl -fsS "$PYRUA_PRO2_URL/v1/tasks" -o "$output/catalog.json" 2>/dev/null; then break; fi
  kill -0 "$pid"
  sleep 1
done
"$study_python" - "$output/catalog.json" <<'PY'
import json, sys
tasks = json.load(open(sys.argv[1]))['tasks']
found = {t['case_id']: t['max_steps'] for t in tasks if t['suite']=='libero_spatial' and t['task_id']==0}
assert all(found[k] == 220 for k in ('BASE', 'D07', 'D10')), found
PY
export PYTHONPATH="$project_dir:$study_path:$bundle/service-source"
"$study_python" -m experiments.pyrua_reproduction.pro2_bridge.model_preflight "$output/preflight" > "$output/preflight.log" 2>&1
echo "Local VLA, SAM3 and RGB-D preflight passed"
for variant in BASE D07 D10; do
  echo "Starting $variant"
  if PYRUA_PRO2_VARIANT="$variant" "$study_python" -m experiments.pyrua_reproduction.pro2_bridge.model_runtime \
      B --suite libero_spatial --task 0 --seed 142 --out "$output/$variant" > "$output/$variant.log" 2>&1; then
    echo "$variant supervisor completed"
  else
    echo "$variant supervisor reported a technical issue; attempting remaining planned cases once"
  fi
done
