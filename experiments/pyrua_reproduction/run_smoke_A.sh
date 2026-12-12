#!/usr/bin/env bash
set -euo pipefail
source '/home/caviar/agentic robot/experiments/pyrua_reproduction/environment.sh'
export CODEX_HOME=/tmp/pyrua-execution-codex-home
output="$PYRUA_STUDY_ROOT/smoke-A-t7-s2-attempt3-seeded"
[[ ! -e "$output" ]] || { echo "Output already exists"; exit 2; }
memory="${output}-memory"
mkdir -p "$memory/global"
touch "$memory/MEMORY.md"
cp "$PYRUA_STUDY_ROOT/smoke-B-t7-s2-attempt1/workspace/guides/"*.md "$memory/global/"
cd "$RPENT_ROOT"
"$PYRUA_PYTHON" -m rpent.cli.main --robot libero --suite libero_spatial_swap --task 7 --seed 2 \
  --planner codex --model gpt-6-astra --reasoning-effort high \
  --max-turns 40 --planner-timeout-s 7200 --cuda-device 0 \
  --memory-profile local --memory-dir "$memory" \
  --vla-endpoint http://127.0.0.1:19785 --sam3-endpoint http://127.0.0.1:19786 \
  --output-dir "$output"
