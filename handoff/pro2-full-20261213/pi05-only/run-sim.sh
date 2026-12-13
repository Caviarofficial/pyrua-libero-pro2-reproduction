#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
export FOCUS_REPO="$(cd "$here/../../.." && pwd)"
export PI05_OUTPUT="${PI05_OUTPUT:-$FOCUS_REPO/results/pi05-only}"
sim="${LIBERO_EVAL_ROOT:?Set LIBERO_EVAL_ROOT to LIBERO-Pro-evaluation}"
: "${FROZEN_LIBERO_UTILS:?Set FROZEN_LIBERO_UTILS to the frozen rlinf/envs/libero/utils.py}"
: "${LIBERO_CONFIG_PATH:?Set LIBERO_CONFIG_PATH to the simulator configuration directory}"
export PYTHONPATH="$FOCUS_REPO:$FOCUS_REPO/handoff/pro2-full-20261213:$sim/service-source:$sim/simulator-source"
export LIBERO_PRO_ROOT="$sim/simulator-source"
export LIBERO_REMOTE_TASK_MANIFEST="$sim/service-source/assets/task_manifest.json"
export LIBERO_REMOTE_BDDL_ROOT="$sim/service-source/assets/bddl/libero-pro2.0-1680-v1"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
exec "${SIM_PYTHON:-python3}" "$here/paired_rollout.py" "$@"
