#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$kit/../.." && pwd)"
cd "$repo"
mode="${1:?Usage: launch.sh list | check RUNTIME OUTPUT | smoke RUNTIME OUTPUT | run RUNTIME OUTPUT}"
if [[ "$mode" == list ]]; then
    exec env PYTHONPATH="$repo" python3 "$kit/prepare.py" --list
fi
[[ "$mode" == check || "$mode" == smoke || "$mode" == run ]]
runtime="$(realpath "${2:?Provide a prepared runtime directory}")"
out="$(realpath -m "${3:?Provide a dedicated output directory}")"
[[ "$out" != "$runtime" && "$out" != "$repo" ]]
export PRO2_INSTALL="${TP68_OFFICIAL:-$runtime/official/install}"
export PRO2_PYTHON="${TP68_SIM_PYTHON:-$runtime/sim-env/bin/python}"
export PYRUA_PYTHON="${TP68_MODEL_PYTHON:-$runtime/model-env/bin/python}"
export PYRUA_FORMAL_ROOT="$runtime/formal-v2" PYRUA_REPRO_ROOT="$runtime/repro"
export RPENT_ROOT="$PYRUA_FORMAL_ROOT/rpent"
export RPENT_REPO_ROOT="$RPENT_ROOT"
export RPENT_RLINF_ROOT="$PYRUA_FORMAL_ROOT/venv/lib/python3.11/site-packages"
export PI05_CHECKPOINT_PATH="${TP68_PI05:-$runtime/weights/pi05}"
export SAM3_CHECKPOINT_PATH="${TP68_SAM3:-$runtime/weights/sam3.pt}"
export OPENPI_DATA_HOME="$runtime/openpi-data" HF_HOME="$runtime/hf-cache"
export PYRUA_TP_NODE="${TP68_NODE:-$runtime/node/bin/node}"
export PYRUA_TP_CODEX_ROOT="${TP68_CODEX_ROOT:-$runtime/codex}"
export PYRUA_TP_CODEX_ENTRY="$PYRUA_TP_CODEX_ROOT/node_modules/@openai/codex/bin/codex.js"
export CODEX_BIN="$repo/experiments/pyrua_reproduction/efficiency_v3/isolated_cli.py"
export PYRUALEAN_CODEX_BIN="$CODEX_BIN"
vendor="$PYRUA_REPRO_ROOT/vendor/src"
liberopro="$vendor/LIBERO-PRO-d1e11fb181b8544487d27742c0caa3a4d46452ad"
openpi="$vendor/openpi-a560f4dd8205b8423ecd4c8a0fabb5f54140b8a0"
export LIBERO_PRO_ASSET_PATH="$PRO2_INSTALL/simulator-source/libero/libero/assets"
export LIBERO_CONFIG_PATH="$runtime/libero-config"
export PYTHONPATH="${TP68_PYTHON_OVERLAY:+$TP68_PYTHON_OVERLAY:}$PYRUA_FORMAL_ROOT/pyrua/src:$RPENT_ROOT:$RPENT_RLINF_ROOT:$liberopro:$openpi/src:$openpi/packages/openpi-client/src:$vendor/sam3-c1f6b1e83967c912f675d8975d437ccdc41e17d8:$PRO2_INSTALL/service-source:$PRO2_INSTALL/simulator-source:$repo"
export LIBERO_TYPE=pro ROBOT_PLATFORM=LIBERO MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES="${TP68_GPU:-0}" MUJOCO_EGL_DEVICE_ID="${TP68_GPU:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYRUA_CONSTRUCTOR_SEED=1 RPENT_SAM3_DEVICE=cpu
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset PYRUA_PRO2_PREFIX_AUDIT PYRUA_PRO2_ACTION_AUDIT PYRUA_PRO2_MOTION_AUDIT
unset PYRUA_PRO2_CANDIDATE_ARM PYRUA_PRO2_CANDIDATE_MONITOR PYRUA_PRO2_PREFIX_PROOF PYRUA_PRO2_MATCHED_VLA_SEED
unset CODEX_BASE_URL CODEX_API_KEY OPENAI_API_KEY OPENAI_BASE_URL
[[ -z "${LIBERO_ROBOT_BASE:-}${PI05_NORM_STATS_PATH:-}" ]]
test -x "$PYRUA_PYTHON" && test -x "$PRO2_PYTHON" && test -x "$PYRUA_TP_NODE"
test -s "$PI05_CHECKPOINT_PATH/model.safetensors" && test -s "$SAM3_CHECKPOINT_PATH"
test -s "$PRO2_INSTALL/service-source/assets/task_manifest.json"
if [[ "$mode" == run ]]; then
    test -s /tmp/pyrua-execution-codex-home/auth.json || {
        echo 'Use your Codex CLI login in /tmp/pyrua-execution-codex-home before run.' >&2; exit 2;
    }
fi
"$PYRUA_PYTHON" "$kit/prepare.py" --runtime "$runtime" --official "$PRO2_INSTALL" --output "$out"
engine="$(mktemp -d "$out/preflight.XXXXXXXX")"
export PYRUA_V3_MODEL_PREFLIGHT="$engine/model-environment.json"
"$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.model_preflight --output "$PYRUA_V3_MODEL_PREFLIGHT"
"$PYRUA_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
"$CODEX_BIN" --version | grep -Fx 'codex-cli 0.155.1'
/usr/bin/bwrap --ro-bind / / -- true
export PYRUA_V3_CATALOG_SERVER="$repo/handoff/pro2-full-20261213/catalog_server.py"
port="$("$PYRUA_PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
export PYRUA_PRO2_URL="http://127.0.0.1:$port"
(
    export LIBERO_PRO_ROOT="$PRO2_INSTALL/simulator-source"
    export LIBERO_REMOTE_BACKEND=libero LIBERO_REMOTE_AUTHENTICATION_REQUIRED=false
    export LIBERO_REMOTE_ALLOW_DIRECT_SESSIONS=true LIBERO_REMOTE_MAX_SESSIONS=1
    export LIBERO_REMOTE_MAX_ACTIVE_SESSIONS_PER_OWNER=1 LIBERO_REMOTE_WORKER_TIMEOUT_SECONDS=120
    export LIBERO_REMOTE_SCHEDULER_DB_PATH="$engine/scheduler.sqlite"
    export LIBERO_REMOTE_TASK_MANIFEST="$PRO2_INSTALL/service-source/assets/task_manifest.json"
    export LIBERO_REMOTE_BDDL_ROOT="$PRO2_INSTALL/service-source/assets/bddl/libero-pro2.0-1680-v1"
    export PYTHONPATH="$PRO2_INSTALL/service-source:$PRO2_INSTALL/simulator-source:$repo"
    exec "$PRO2_PYTHON" "$PYRUA_V3_CATALOG_SERVER" --port "$port" --output "$engine/server"
) >"$engine/server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
for ((tries=0;tries<60;tries++)); do
    if curl -fsS --max-time 1 "$PYRUA_PRO2_URL/v1/health" -o "$engine/health.json" 2>/dev/null; then break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then tail -30 "$engine/server.log" >&2; exit 1; fi
    sleep 1
done
test -s "$engine/health.json"
proof="$repo/reports/pyrua-pro2-plan/efficiency-v3/pro2-prefix-wire-8-after/play/prefix-proof.json"
if [[ "$mode" == smoke ]]; then
    "$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.probe_play \
        --server "$PYRUA_PRO2_URL" --output "$engine/scripted-tp" \
        --codex "$CODEX_BIN" --prefix-proof "$proof"
    exit
fi
"$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.confirm_reset     "$PYRUA_PRO2_URL" "$kit/stage3-plan.json" "$engine/reset-results.json"
if [[ "$mode" == run ]]; then
    "$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.supervisor         --plan "$kit/stage3-plan.json" --root "$out" --authorization "$out/scope.json"         --python "$PYRUA_PYTHON" --baseline-cli "$CODEX_BIN"         --selection "$runtime/tp-selection.json" --prefix-proof "$proof"
fi
