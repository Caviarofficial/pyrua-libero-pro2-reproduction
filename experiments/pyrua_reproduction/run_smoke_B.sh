#!/usr/bin/env bash
set -euo pipefail
source '/home/caviar/agentic robot/experiments/pyrua_reproduction/environment.sh'
export CODEX_HOME=/tmp/pyrua-execution-codex-home
cd "$PYRUA_STUDY_ROOT/pyrua"
output="$PYRUA_STUDY_ROOT/smoke-B-t7-s2-attempt2-seeded"
[[ ! -e "$output" ]] || { echo "Output already exists"; exit 2; }
"$PYRUA_PYTHON" -m pyrualean play --robot libero --arm cells --runtime codex \
  --suite libero_spatial_swap --task 7 --seed 2 --model gpt-6-astra \
  --reasoning high --primitives full --guides --images on-demand --feedback pure \
  --max-turns 40 --budget-s 7200 --cuda-device 0 \
  --vla-endpoint http://127.0.0.1:19785 --sam3-endpoint http://127.0.0.1:19786 \
  --codex-bin /usr/lib/chatgpt/resources/codex \
  --codex-home /tmp/pyrua-execution-codex-home --out "$output"
