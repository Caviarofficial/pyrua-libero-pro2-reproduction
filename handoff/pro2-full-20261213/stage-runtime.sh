#!/usr/bin/env bash
# Run on the source machine. Resume an interrupted copy by reusing destination.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
destination="${1:?Specify the runtime payload directory on a transfer disk}"
mkdir -p "$destination"
destination="$(realpath "$destination")"
base="$("$PYRUA_PYTHON" -c 'import sys;print(sys.base_prefix)')"
echo "Staging non-secret runtime to $destination"
copy() {
    local source="$1" target="$2"
    shift 2
    local link_options=()
    if [[ "${PRO2_STAGE_LINK_SAME_VOLUME:-0}" == 1 ]] &&
       [[ "$(stat -c %d "$source")" == "$(stat -c %d "$destination")" ]]; then
        link_options=(--link-dest="$(realpath "$source")")
    fi
    mkdir -p "$destination/$target"
    rsync -a --info=progress2 "${link_options[@]}" "$@" --exclude=.git --exclude=auth.json --exclude=.netrc --exclude=__pycache__ \
        "$source/" "$destination/$target/"
}
copy "$PYRUA_FORMAL_ROOT/venv" formal-v2/venv
copy "$PYRUA_FORMAL_ROOT/pyrua/src" formal-v2/pyrua/src
copy "$PYRUA_FORMAL_ROOT/rpent" formal-v2/rpent
copy "$PYRUA_FORMAL_ROOT/liberopro-config" formal-v2/liberopro-config
for name in allocation.json protocol.json; do cp -p "$PYRUA_FORMAL_ROOT/$name" "$destination/formal-v2/$name"; done
copy "$base" repro/envs/probe-ubuntu22-py311
for name in LIBERO-PRO-d1e11fb181b8544487d27742c0caa3a4d46452ad LIBERO-a8323074d93a09e32bd898630a70531b1f51bc77 openpi-a560f4dd8205b8423ecd4c8a0fabb5f54140b8a0 sam3-c1f6b1e83967c912f675d8975d437ccdc41e17d8; do
    if [[ "$name" == LIBERO-PRO-* ]]; then
        # Installed namespace lives under liberopro/. An unused libero/libero
        # junction in this source checkout cannot be read on some NTFS mounts.
        copy "$PYRUA_REPRO_ROOT/vendor/src/$name" "repro/vendor/src/$name" --exclude=/libero/libero
    else
        copy "$PYRUA_REPRO_ROOT/vendor/src/$name" "repro/vendor/src/$name"
    fi
done
copy "$PRO2_INSTALL/service-source" official/install/service-source
copy "$PRO2_INSTALL/simulator-source" official/install/simulator-source
copy "$(dirname "$(dirname "$PRO2_PYTHON")")" official/env
copy "$PI05_CHECKPOINT_PATH" weights/pi05 --exclude=.cache
rsync -a --info=progress2 -- "$SAM3_CHECKPOINT_PATH" "$destination/weights/sam3.pt"
copy "$OPENPI_DATA_HOME" openpi-data
copy "$PORTABLE_CODEX_PACKAGE" codex-runtime
mkdir -p "$destination/node/bin" "$destination/hf-cache"
cp -p -- "$PORTABLE_CODEX_NODE" "$destination/node/bin/node"
python3 - "$destination" "$base" "$(dirname "$(dirname "$PRO2_PYTHON")")" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
(p/'origin-prefixes.json').write_text(json.dumps(dict(py311=sys.argv[2],simulator=sys.argv[3]),indent=2)+'\n')
(p/'.complete').write_text('runtime copy complete\n')
PY
