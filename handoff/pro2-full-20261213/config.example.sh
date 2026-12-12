# Keep this local. Copy to config.local.sh and set the existing locations.
# Source package layout is detected automatically.
RUNTIME_ROOT=/mnt/pyrua-pro2-runtime
PYRUA_FORMAL_ROOT="$RUNTIME_ROOT/formal-v2"
PYRUA_REPRO_ROOT="$RUNTIME_ROOT/repro"
PYRUA_PYTHON="$PYRUA_FORMAL_ROOT/venv/bin/python"
PRO2_INSTALL="$RUNTIME_ROOT/official/install"
PRO2_PYTHON="$RUNTIME_ROOT/official/env/bin/python"
PI05_CHECKPOINT_PATH="$RUNTIME_ROOT/weights/pi05"
SAM3_CHECKPOINT_PATH="$RUNTIME_ROOT/weights/sam3.pt"
OPENPI_DATA_HOME="$RUNTIME_ROOT/openpi-data"
HF_HOME="$RUNTIME_ROOT/hf-cache"
PORTABLE_CODEX_NODE="$RUNTIME_ROOT/node/bin/node"
PORTABLE_CODEX_PACKAGE="$RUNTIME_ROOT/codex-runtime"
PORTABLE_CODEX_ENTRY="$PORTABLE_CODEX_PACKAGE/node_modules/@openai/codex/bin/codex.js"
# On the new host, use its own already authenticated Codex CLI.
LOCAL_CODEX_AUTH="$HOME/.codex/auth.json"
# Local single worker. Keep model and renderer device indices consistent.
GPU_ID=0
