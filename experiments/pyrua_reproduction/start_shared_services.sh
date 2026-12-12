#!/usr/bin/env bash
set -euo pipefail
source '/home/caviar/agentic robot/experiments/pyrua_reproduction/environment.sh'
mkdir -p "$PYRUA_STUDY_ROOT/shared-services"
vla_pid=''
sam_pid=''
cleanup() {
  [[ -z "$vla_pid" ]] || kill "$vla_pid" 2>/dev/null || true
  [[ -z "$sam_pid" ]] || kill "$sam_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
"$PYRUA_PYTHON" "$RPENT_ROOT/rpent/robots/components/pi05_vla_server.py" \
  --embodiment libero --transport http --host 127.0.0.1 --port 19785 \
  > "$PYRUA_STUDY_ROOT/shared-services/vla.log" 2>&1 &
vla_pid=$!
"$PYRUA_PYTHON" "$RPENT_ROOT/rpent/robots/components/sam3_server.py" \
  --transport http --host 127.0.0.1 --port 19786 \
  > "$PYRUA_STUDY_ROOT/shared-services/sam3.log" 2>&1 &
sam_pid=$!
printf '%s\n' "$vla_pid" > "$PYRUA_STUDY_ROOT/shared-services/vla.pid"
printf '%s\n' "$sam_pid" > "$PYRUA_STUDY_ROOT/shared-services/sam3.pid"
wait "$vla_pid" "$sam_pid"
