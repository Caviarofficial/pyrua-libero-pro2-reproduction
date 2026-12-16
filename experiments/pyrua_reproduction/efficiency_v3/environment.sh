#!/usr/bin/env bash
# Candidate subshell only. The frozen environment and mounts stay untouched.

configure_v3_environment() {
    local workspace="$1" bundle_root="$2" libero_config="$3" dependency_overlay="${4:?Provide a private overlay directory}"
    test -d "$bundle_root" && test -s "$libero_config" || return 1
    if [[ -n "${LIBERO_ROBOT_BASE:-}${PI05_NORM_STATS_PATH:-}" ]]; then
        printf '%s\n' 'Unexpected robot-base or normalization override' >&2
        return 1
    fi
    # Source version, weights and settings always start at the authoritative script.
    source "$workspace/experiments/pyrua_reproduction/v2/environment.sh"
    local old_mount="/media/caviar/CB11C1184414F5E2"
    local name value
    for name in PYRUA_STUDY_ROOT PYRUA_REPRO_ROOT PYRUA_FORMAL_ROOT RPENT_ROOT RPENT_REPO_ROOT RPENT_RLINF_ROOT PYTHONPATH LIBERO_PRO_ASSET_PATH; do
        value="${!name}"
        printf -v "$name" '%s' "${value//"$old_mount"/"$bundle_root"}"
        export "$name"
    done
    export PYRUA_PYTHON="$PYRUA_REPRO_ROOT/envs/probe-ubuntu22-py311/bin/python3.11"
    local upstream="$workspace/.venvs/rpent-upstream-py311/lib/python3.11/site-packages"
    local base="$PYRUA_REPRO_ROOT/envs/probe-ubuntu22-py311/lib/python3.11/site-packages"
    test -f "$upstream/uvicorn/_ansi.py" && test -d "$base/uvicorn-0.54.0.dist-info" || return 1
    test -d "$upstream/uvicorn-0.54.0.dist-info" || return 1
    mkdir "$dependency_overlay" || return 1
    ln -s "$upstream/uvicorn" "$dependency_overlay/uvicorn"
    ln -s "$upstream/uvicorn-0.54.0.dist-info" "$dependency_overlay/uvicorn-0.54.0.dist-info"
    local pro_service="$bundle_root/agentic robot/third-benchmarks/LIBERO-Pro2.0/install/LIBERO-Pro-evaluation"
    export PYTHONPATH="$PYRUA_FORMAL_ROOT/pyrua/src:$RPENT_ROOT:$dependency_overlay:$RPENT_RLINF_ROOT:$pro_service/service-source:$PYTHONPATH:$workspace"
    export LIBERO_CONFIG_PATH="$(dirname "$libero_config")"
    export PI05_CHECKPOINT_PATH="$workspace/local-weights/pi05/RLinf-Pi05-LIBERO-130-fullshot-SFT"
    export SAM3_CHECKPOINT_PATH="$workspace/local-weights/sam3/sam3.pt"
    export CODEX_BIN="$workspace/experiments/pyrua_reproduction/efficiency_v3/network_cli.py"
    export PYRUALEAN_CODEX_BIN="$CODEX_BIN"
    export PYTHONDONTWRITEBYTECODE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
    export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
    export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"
    test -x "$PYRUA_PYTHON" && test -d "$RPENT_ROOT" && test -d "$dependency_overlay" && test -d "$pro_service"
}
