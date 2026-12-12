#!/usr/bin/env bash
export PYRUA_STUDY_ROOT='/media/caviar/CB11C1184414F5E2/agentic robot/pyrua-reproduction-20261211'
export PYRUA_REPRO_ROOT='/media/caviar/CB11C1184414F5E2/agentic robot/rpent-reproduction'
export PYRUA_PYTHON="$PYRUA_REPRO_ROOT/envs/probe-ubuntu22-py311/bin/python"
export RPENT_ROOT="$PYRUA_STUDY_ROOT/rpent" RPENT_REPO_ROOT="$PYRUA_STUDY_ROOT/rpent"
export RPENT_RLINF_ROOT="$PYRUA_STUDY_ROOT/rlinf-scene-seeded"
export PYTHONPATH="$PYRUA_STUDY_ROOT/sdk-deps:$RPENT_RLINF_ROOT:$PYRUA_STUDY_ROOT/pyrua/src:$RPENT_ROOT:$PYRUA_REPRO_ROOT/vendor/src/LIBERO-PRO-d1e11fb181b8544487d27742c0caa3a4d46452ad:$PYRUA_REPRO_ROOT/vendor/src/openpi-a560f4dd8205b8423ecd4c8a0fabb5f54140b8a0/src:$PYRUA_REPRO_ROOT/vendor/src/openpi-a560f4dd8205b8423ecd4c8a0fabb5f54140b8a0/packages/openpi-client/src"
export PI05_CHECKPOINT_PATH='/home/caviar/agentic robot/local-weights/pi05/RLinf-Pi05-LIBERO-130-fullshot-SFT'
export SAM3_CHECKPOINT_PATH='/home/caviar/agentic robot/local-weights/sam3/sam3.pt'
export LIBERO_TYPE=pro MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

export RPENT_SAM3_DEVICE=cpu
export CODEX_BIN=/usr/lib/chatgpt/resources/codex
export PYTHONHASHSEED=0
