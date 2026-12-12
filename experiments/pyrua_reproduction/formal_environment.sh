#!/usr/bin/env bash
source '/home/caviar/agentic robot/experiments/pyrua_reproduction/environment.sh'
export PYRUA_FORMAL_ROOT="$PYRUA_STUDY_ROOT/formal-v1"
export RPENT_ROOT="$PYRUA_FORMAL_ROOT/rpent" RPENT_REPO_ROOT="$PYRUA_FORMAL_ROOT/rpent"
export PYTHONPATH="$RPENT_ROOT:$PYTHONPATH"
export CODEX_BIN='/home/caviar/agentic robot/experiments/pyrua_reproduction/runtime-codex-0155/node_modules/.bin/codex'
export CODEX_AUTO_COMPACT_TOKEN_LIMIT=945000
unset CODEX_BASE_URL CODEX_API_KEY CODEX_MODEL_CONTEXT_WINDOW CODEX_SERVICE_TIER OPENAI_BASE_URL OPENAI_API_KEY
