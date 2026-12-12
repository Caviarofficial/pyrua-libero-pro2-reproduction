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
shift
if [[ "$#" == 1 && "$1" =~ ^[0-9]+$ ]]; then
    set -- --task "$1"
fi
mkdir "$output"
output="$(realpath "$output")"
set -a
source "$bundle/server.env"
set +a
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 LIBERO_REMOTE_AUTHENTICATION_REQUIRED=false
export PYRUA_PRO2_NATIVE_POLICY=1 PYRUA_PRO2_GOAL_AUDIT=1
unset PYRUA_PRO2_PREFIX_PROOF PYRUA_PRO2_MATCHED_VLA_SEED
port="$("$study_python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
export PYRUA_PRO2_URL="http://127.0.0.1:$port"
PYTHONPATH="$bundle/service-source:$bundle/simulator-source" "$bundle_root/envs/libero-pro/bin/python" \
    -m experiments.pyrua_reproduction.pro2_bridge.server --port "$port" --output "$output/server" --dual-resolution > "$output/server.log" 2>&1 &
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
export PYTHONPATH="$project_dir:$study_path:$bundle/service-source"
"$study_python" -m experiments.pyrua_reproduction.pro2_bridge.formal_matrix \
    "$project_dir/reports/pyrua-pro2-plan/proposed-long-cases.json" "$output/catalog.json" "$PYRUA_FORMAL_ROOT" "$output" "$@"
run_row() {
    PYRUA_PRO2_VARIANT="$variant" PYRUA_PRO2_INIT_STATE_ID="$init" \
        PYRUA_PRO2_MAX_STEPS="$max_steps" PYRUA_PRO2_EXPECTED_INITIAL_STATE="$fingerprint" \
        "$study_python" -m experiments.pyrua_reproduction.pro2_bridge.model_runtime \
        B --suite libero_10 --task "$task_id" --seed "$seed" --out "$folder/$variant" \
        > "$folder/$variant.log" 2>&1
}
failures=0
while read -r task_id seed init variant max_steps fingerprint; do
    folder="$output/t$task_id/s$seed"
    mkdir -p "$folder"
    echo "Starting formal Long $task_id seed=$seed init=$init $variant"
    if ! run_row; then
        echo "Technical retry at Long $task_id seed=$seed $variant"
        if [[ -d "$folder/$variant" ]]; then
            mv -- "$folder/$variant" "$folder/$variant-technical-attempt-1"
        fi
        mv -- "$folder/$variant.log" "$folder/$variant-technical-attempt-1.log"
        if ! run_row; then
            echo "Technical retry failed at Long $task_id seed=$seed $variant"
            failures=$((failures + 1))
            continue
        fi
    fi
    echo "Completed formal Long $task_id seed=$seed $variant"
    if [[ -n "${PYRUA_PRO2_FORMAL_REPORT_DIR:-}" ]]; then
        if "$study_python" -m experiments.pyrua_reproduction.pro2_bridge.audit_formal_long \
            "$output" "$PYRUA_PRO2_FORMAL_REPORT_DIR" --row "$task_id" "$seed" "$variant"; then
            echo "Registered formal Long $task_id seed=$seed $variant"
        else
            echo "Audit pending at Long $task_id seed=$seed $variant"
            failures=$((failures + 1))
        fi
    fi
done < "$output/execution-order.txt"
[[ "$failures" == 0 ]]
