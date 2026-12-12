"""Select an explicit guard while reusing the unmodified v2 runtime."""
import json
import os
from pathlib import Path
import runpy
import sys
import types

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
sys.path.insert(0, str(WORKSPACE))
variant, output = sys.argv[1:]
if variant == 'candidate':
    from experiments.pyrua_reproduction.input_candidate.request_guard import RequestGuard as CandidateGuard
    episodes = json.loads((WORKSPACE / 'reports/pyrua-research-refresh-20261211/result-analysis.json').read_text())['episodes']
    previous = next(e for e in episodes if e['arm'] == 'B' and e['suite'] == 'libero_object_swap' and e['task'] == 2 and e['seed'] == 0)
    common = (Path(previous['output']) / 'actual-task-prompt.txt').read_text().split('# Task card')[0]
    class Guard(CandidateGuard):
        def __init__(self, upstream, limit, ledger):
            super().__init__(upstream, limit, ledger, common_prompt=common)
else:
    from experiments.pyrua_reproduction.input_candidate.capture_guard import RequestGuard as Guard
module = types.ModuleType('request_guard')
module.RequestGuard = Guard
sys.modules['request_guard'] = module
v2 = HERE.parent / 'v2'
sys.path.insert(0, str(v2))
sys.argv = [str(v2 / 'runtime.py'), 'B', '--suite', 'libero_object_swap',
            '--task', '2', '--seed', '0', '--out', output]
runpy.run_path(str(v2 / 'runtime.py'), run_name='__main__')
