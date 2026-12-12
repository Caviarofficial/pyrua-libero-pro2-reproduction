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
mode="${2:-triplet}"
server_flags=()
case "$mode" in
    triplet) ;;
    base-fidelity|dynamic-fidelity)
        server_flags+=(--dual-resolution)
        export PYRUA_PRO2_NATIVE_POLICY=1 PYRUA_PRO2_GOAL_AUDIT=1
        ;;
    shared-prefix)
        server_flags+=(--shared-prefix)
        export PYRUA_PRO2_NATIVE_POLICY=1 PYRUA_PRO2_GOAL_AUDIT=1
        ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
mkdir "$output"
output="$(realpath "$output")"
set -a
source "$bundle/server.env"
set +a
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 LIBERO_REMOTE_AUTHENTICATION_REQUIRED=false
port="$("$study_python" -c 'import socket; s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')"
export PYRUA_PRO2_URL="http://127.0.0.1:$port"
PYTHONPATH="$bundle/service-source:$bundle/simulator-source" "$bundle_root/envs/libero-pro/bin/python" \
    -m experiments.pyrua_reproduction.pro2_bridge.server --port "$port" --output "$output/server" "${server_flags[@]}" > "$output/server.log" 2>&1 &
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
"$study_python" - "$output" "$mode" <<'PY'
import json
import os
from pathlib import Path
import sys

project = Path('reports/pyrua-pro2-plan')
out = Path(sys.argv[1])
matrix = json.loads((project / 'proposed-long-cases.json').read_text())
catalog = json.loads((out / 'catalog.json').read_text())
live = {r['case_id']: r for r in catalog['tasks'] if r['suite'] == 'libero_10' and r['task_id'] == 8}
rows = [r for r in matrix['runs'] if r['suite'] == 'libero_10' and r['base_task_id'] == 8]
assert set((r['seed'],r['init_state_id'],r['case_id']) for r in rows) == {
    (seed,init,case) for seed,init in ((142,0),(143,1)) for case in ('BASE','D07','D10')}
assert len(rows) == 6
if sys.argv[2] == 'shared-prefix':
    rows = [r for r in rows if r['seed'] == 143 and r['init_state_id'] == 1]
    assert {r['case_id'] for r in rows} == {'BASE', 'D07', 'D10'} and len(rows) == 3
if sys.argv[2] in {'base-fidelity', 'dynamic-fidelity'}:
    for seed in (142, 143):
        qualified = json.loads((project / 'fidelity-repair' / f's{seed}-no-model.json').read_text())
        assert qualified['passed'] and qualified['seed'] == seed
    if sys.argv[2] == 'base-fidelity':
        rows = [r for r in rows if r['case_id'] == 'BASE']
    else:
        rows = [r for r in rows if r['case_id'] in {'D07', 'D10'}]
        paired_base = json.loads((project / 'fidelity-repair' / 'BASE逐步子目标汇总.json').read_text())
        old_base = {r['seed']: r for r in paired_base}
        assert len(rows) == 4 and set(old_base) == {142, 143}
resume = os.environ.get('PYRUA_PRO2_COMPLETED_ROOT')
lines = []
for r in rows:
    seed, init, case = r['seed'], r['init_state_id'], r['case_id']
    assert live[case]['max_steps'] == r['max_steps'] == 520
    trace = json.loads((project / 'long-no-model-acceptance' / f't8-s{seed}.json').read_text())
    approved = next(c for c in trace['configuration'] if c['case_id'] == case)
    assert all(approved[k] == r[k] for k in ('bddl_sha256','seed','init_state_id','max_steps'))
    r['initial_state_fingerprint'] = trace['official'][case]['reset']['initial_state_fingerprint']
    if sys.argv[2] == 'dynamic-fidelity':
        assert old_base[seed]['init'] == init
        assert old_base[seed]['initial_fingerprint'] == r['initial_state_fingerprint']
    r['previous_completed'] = False
    if resume:
        previous = Path(resume) / f's{seed}' / case
        transport = previous / 'transport-report.json'
        if transport.is_file() and json.loads(transport.read_text())['transport_passed']:
            if not (previous / 'episode/result.json').is_file():
                raise RuntimeError(f'Missing result from completed case {case}/{seed}')
            r['previous_completed'] = True
            continue
    lines.append(f'{seed} {init} {case} {r["max_steps"]} {r["initial_state_fingerprint"]}\n')
(out / 'six-case-plan.json').write_text(json.dumps(rows,indent=2)+'\n')
(out / 'execution-order.txt').write_text(''.join(lines))
PY
export PYTHONPATH="$project_dir:$study_path:$bundle/service-source"
if [[ "$mode" == shared-prefix ]]; then
    "$study_python" -m experiments.pyrua_reproduction.pro2_bridge.shared_prefix \
        "$PYRUA_PRO2_URL" "$project_dir/reports/pyrua-pro2-plan/long-no-model-acceptance/t8-s143-recheck.json" \
        "$output/prefix-qualification.json" > "$output/prefix-qualification.log" 2>&1
    echo "Shared prefix qualified"
    export PYRUA_PRO2_PREFIX_PROOF="$output/prefix-qualification.json"
    export PYRUA_PRO2_MATCHED_VLA_SEED=143
elif [[ "$mode" != triplet ]]; then
    "$study_python" -m experiments.pyrua_reproduction.pro2_bridge.dual_host_check \
        "$PYRUA_PRO2_URL" "$output/no-model-host-check.json" > "$output/no-model-host-check.log" 2>&1
fi
while read -r seed init variant max_steps fingerprint; do
    mkdir -p "$output/s$seed"
    echo "Starting seed=$seed init=$init $variant"
    if PYRUA_PRO2_VARIANT="$variant" PYRUA_PRO2_INIT_STATE_ID="$init" \
       PYRUA_PRO2_MAX_STEPS="$max_steps" PYRUA_PRO2_EXPECTED_INITIAL_STATE="$fingerprint" \
       "$study_python" -m experiments.pyrua_reproduction.pro2_bridge.model_runtime \
       B --suite libero_10 --task 8 --seed "$seed" --out "$output/s$seed/$variant" \
       > "$output/s$seed/$variant.log" 2>&1; then
        if [[ "$mode" == shared-prefix ]]; then
            "$study_python" -c 'from pathlib import Path; import sys; from experiments.pyrua_reproduction.pro2_bridge.shared_prefix import check_rng; check_rng(Path(sys.argv[1]))' "$output"
        fi
        echo "Supervisor completed seed=$seed $variant"
    else
        echo "Supervisor stopped seed=$seed $variant"
        exit 1
    fi
done < "$output/execution-order.txt"
