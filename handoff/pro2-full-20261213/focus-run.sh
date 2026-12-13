#!/usr/bin/env bash
# Run the selected, evidence-qualified episodes from an already configured host.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$root/results/focus-14}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
exec 9>"$out/.focus-run.lock"
flock -n 9 || { echo "Another worker owns $out" >&2; exit 1; }
plan="$here/全清单6752.json"
rows="$here/focus-14.txt"
args=("$plan" "$here/focus-evidence/gate.json" "$out" --stage 0 1 2 --row-file "$rows")
audit() {
    python3 - "$plan" "$rows" "$out" "$1" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
plan, selection, output = map(Path, sys.argv[1:4])
required = int(sys.argv[4])
ids = selection.read_text().split()
if len(ids) != len(set(ids)) or len(ids) != 14:
    raise SystemExit("Invalid short-test selection")
ledger = output / "ledger.json"
rows = {}
if ledger.exists():
    data = json.loads(ledger.read_text())
    sha = hashlib.sha256(plan.read_bytes().replace(b'\r\n', b'\n').replace(b'\r', b'\n')).hexdigest()
    if data['plan_sha256'] != sha:
        raise SystemExit("The ledger belongs to a different plan")
    rows = data['rows']
    if set(rows).difference(ids):
        raise SystemExit("Choose an output directory dedicated to these 14 episodes")
for row_id, row in rows.items():
    if (row['id'] != row_id or type(row['success']) is not bool or
        row['calls'] < 1 or not 0 <= row['steps'] <= row['max_steps']):
        raise SystemExit(f"Invalid registered receipt: {row_id}")
if len(rows) < required:
    raise SystemExit(f"Registered {len(rows)}/14. Inspect the attempt logs in {output}")
print(len(rows))
PY
}
registered="$(audit 0)"
if ((registered < 14)); then
    bash "$here/launch.sh" server-smoke --suite libero_object --task 1 --seed 142 --init 0
    bash "$here/launch.sh" queue-preview "${args[@]}"
    if ((registered == 0)); then
        bash "$here/launch.sh" run "${args[@]}" --limit 1
        audit 1
    fi
    bash "$here/launch.sh" run "${args[@]}"
fi
if [[ -e "$out/ledger.json" ]]; then
    python3 "$here/summarize.py" "$plan" "$out/ledger.json" "$out/summary.json" --row-file "$rows"
fi
audit 14
