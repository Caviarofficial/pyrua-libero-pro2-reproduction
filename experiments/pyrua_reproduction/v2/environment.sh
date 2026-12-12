#!/usr/bin/env bash
export PYRUA_STUDY_ROOT='/media/caviar/CB11C1184414F5E2/agentic robot/pyrua-reproduction-20261211'
export PYRUA_REPRO_ROOT='/media/caviar/CB11C1184414F5E2/agentic robot/rpent-reproduction'
export PYRUA_FORMAL_ROOT="$PYRUA_STUDY_ROOT/formal-v2"
export PYRUA_PYTHON="$PYRUA_FORMAL_ROOT/venv/bin/python"
export RPENT_ROOT="$PYRUA_FORMAL_ROOT/rpent" RPENT_REPO_ROOT="$PYRUA_FORMAL_ROOT/rpent"
export RPENT_RLINF_ROOT="$PYRUA_FORMAL_ROOT/venv/lib/python3.11/site-packages"
export PYTHONPATH="$PYRUA_FORMAL_ROOT/pyrua/src:$RPENT_ROOT:$PYRUA_REPRO_ROOT/vendor/src/LIBERO-PRO-d1e11fb181b8544487d27742c0caa3a4d46452ad:$PYRUA_REPRO_ROOT/vendor/src/LIBERO-a8323074d93a09e32bd898630a70531b1f51bc77:$PYRUA_REPRO_ROOT/vendor/src/openpi-a560f4dd8205b8423ecd4c8a0fabb5f54140b8a0/src:$PYRUA_REPRO_ROOT/vendor/src/openpi-a560f4dd8205b8423ecd4c8a0fabb5f54140b8a0/packages/openpi-client/src:$PYRUA_REPRO_ROOT/vendor/src/sam3-c1f6b1e83967c912f675d8975d437ccdc41e17d8"
export PI05_CHECKPOINT_PATH='/home/caviar/agentic robot/local-weights/pi05/RLinf-Pi05-LIBERO-130-fullshot-SFT'
export SAM3_CHECKPOINT_PATH='/home/caviar/agentic robot/local-weights/sam3/sam3.pt'
# Reject accidental robot/stat overrides rather than silently changing the study.
if [[ -n "${LIBERO_ROBOT_BASE:-}${PI05_NORM_STATS_PATH:-}" ]]; then
  echo 'Unexpected LIBERO_ROBOT_BASE or PI05_NORM_STATS_PATH override' >&2
  return 1
fi
export LIBERO_TYPE=pro ROBOT_PLATFORM=LIBERO MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export LIBERO_CONFIG_PATH="$PYRUA_FORMAL_ROOT/liberopro-config"
export LIBERO_PRO_ASSET_PATH="$PYRUA_REPRO_ROOT/vendor/src/LIBERO-PRO-d1e11fb181b8544487d27742c0caa3a4d46452ad/liberopro/liberopro/assets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME='/home/caviar/.cache/huggingface'
export OPENPI_DATA_HOME='/home/caviar/.cache/openpi'
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONHASHSEED=0
export RPENT_SAM3_DEVICE=cpu
export PYRUA_CONSTRUCTOR_SEED=1
export CODEX_REAL_BIN='/home/caviar/agentic robot/experiments/pyrua_reproduction/runtime-codex-0155/node_modules/.bin/codex'
export CODEX_BIN='/home/caviar/agentic robot/experiments/pyrua_reproduction/v2/isolated_codex.py'
export PYRUALEAN_CODEX_BIN="$CODEX_BIN"
export CODEX_AUTO_COMPACT_TOKEN_LIMIT=945000
unset CODEX_BASE_URL CODEX_API_KEY CODEX_MODEL_CONTEXT_WINDOW CODEX_SERVICE_TIER OPENAI_BASE_URL OPENAI_API_KEY RLINF_REPO_PATH
