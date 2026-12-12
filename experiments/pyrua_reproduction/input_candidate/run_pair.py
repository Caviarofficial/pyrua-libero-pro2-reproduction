"""Run exactly one B/candidate pair using the frozen episode runtime."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / 'v2'
ROOT = Path(os.environ['PYRUA_STUDY_ROOT']) / os.environ.get('PYRUA_INPUT_PAIR_NAME', 'input-candidate-single-pair')
def main():
    ROOT.mkdir(exist_ok=False)
    frozen = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in V2.glob('*.py')}
    plan = {'suite': 'libero_object_swap', 'task': 2, 'seed': 0,
            'arms': ['B', 'candidate'], 'scope': 'one pair only',
            'baseline_source_hashes': frozen}
    (ROOT / 'plan.json').write_text(json.dumps(plan, indent=2))
    for variant in plan['arms']:
        with (ROOT / (variant + '.log')).open('wb') as log:
            run = subprocess.run([sys.executable, str(HERE / 'run_one.py'), variant,
                                  str(ROOT / variant)], stdout=log, stderr=subprocess.STDOUT)
        if run.returncode:
            raise SystemExit(f'{variant} technical failure; inspect {ROOT}')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in frozen.items())
    sys.path.insert(0, str(V2))
    from batch import pair_audit
    pair_audit(ROOT / 'B', ROOT / 'candidate', ROOT / 'initial-state-pair.json')
    print(str(ROOT), flush=True)

if __name__ == '__main__':
    main()
