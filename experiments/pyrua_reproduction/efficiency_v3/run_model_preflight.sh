#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
workspace="$PWD"
mount_root="${1:?Provide the relocated data mount root}"
libero_config="${2:?Provide a verified LIBERO config.yaml}"
output="${3:?Provide a new preflight JSON path}"
source "$workspace/experiments/pyrua_reproduction/efficiency_v3/environment.sh"
scratch="$(mktemp -d /tmp/pyrua-v3-model-env.XXXXXXXX)"
cleanup_v3_preflight() {
    unlink "$scratch/packages/uvicorn" 2>/dev/null || true
    unlink "$scratch/packages/uvicorn-0.54.0.dist-info" 2>/dev/null || true
    rmdir "$scratch/packages" "$scratch" 2>/dev/null || true
}
trap cleanup_v3_preflight EXIT
configure_v3_environment "$workspace" "$mount_root" "$libero_config" "$scratch/packages"
"$PYRUA_PYTHON" -m experiments.pyrua_reproduction.efficiency_v3.model_preflight --output "$output"
