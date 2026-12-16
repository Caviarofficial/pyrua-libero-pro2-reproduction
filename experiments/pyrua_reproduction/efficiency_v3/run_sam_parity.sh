#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
workspace="$PWD"
mount_root="${1:?Provide the relocated data mount root}"
config="${2:?Provide a verified LIBERO config.yaml}"
output="${3:?Provide a new result path}"
approval="${4:?Provide the approved local SAM3 authorization}"
shift 4
scratch="$(mktemp -d /tmp/pyrua-v3-sam-env.XXXXXXXX)"
cleanup_v3_sam_parity() {
    unlink "$scratch/packages/uvicorn" 2>/dev/null || true
    unlink "$scratch/packages/uvicorn-0.54.0.dist-info" 2>/dev/null || true
    rmdir "$scratch/packages" "$scratch" 2>/dev/null || true
}
trap cleanup_v3_sam_parity EXIT
source "$workspace/experiments/pyrua_reproduction/efficiency_v3/environment.sh"
configure_v3_environment "$workspace" "$mount_root" "$config" "$scratch/packages"
"$PYRUA_PYTHON" - "$approval" "$output" <<'PY'
import json
from pathlib import Path
import sys

grant = json.loads(Path(sys.argv[1]).read_text())
if (grant.get('allow_local_sam3') is not True
        or grant.get('output') != str(Path(sys.argv[2]).resolve())
        or grant.get('purpose') != 'v3_same_frame_parity'):
    raise SystemExit('The authorization does not match this local SAM3 run')
PY
"$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.sam_worker     --checkpoint "$SAM3_CHECKPOINT_PATH" --out "$output" "$@"
