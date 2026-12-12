"""Prepare a separate experimental source tree from the frozen baseline."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil

WORK=Path('/home/caviar/agentic robot')
BASE=Path('/media/caviar/CB11C1184414F5E2/agentic robot/pyrua-reproduction-20261211/formal-v2')
OUT=BASE.parent/'efficiency-v2-20261211'
REPORT=WORK/'reports/pyrua-efficiency-v2'
OUT.mkdir(exist_ok=True)
for name in ('pyrua','rpent'):
    p=OUT/name
    if not p.exists():
        p.symlink_to(BASE/name, target_is_directory=True)
source=OUT/'candidate-src/pyrualean'
if source.exists():
    raise SystemExit('Candidate exists; inspect rather than overwrite')
shutil.copytree(BASE/'pyrua/src/pyrualean',source,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
helper=WORK/'experiments/pyrua_reproduction/efficiency_v2/feedback.py'
shutil.copyfile(helper,source/'efficiency_feedback.py')
path=source/'arms.py'
old=path.read_text()
needle='        result: dict[str, Any] = dict(extra)\n'
assert old.count(needle)==1
patch='''        result: dict[str, Any] = dict(extra)
        from .efficiency_feedback import RecoveryFeedback
        if not hasattr(self, "_efficiency_feedback"):
            self._efficiency_feedback = RecoveryFeedback()
        note = self._efficiency_feedback.update([r.to_dict() for r in records])
        if note and getattr(self, "_efficiency_enabled", True):
            result["recovery_history"] = note
'''
path.write_text(old.replace(needle,patch))
(REPORT/'candidate.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),path.read_text().splitlines(True),fromfile='B/arms.py',tofile='H/arms.py')))
(REPORT/'candidate-manifest.json').write_text(json.dumps(dict(source=str(source.parent),baseline=str(BASE),
    changed_files=['arms.py','efficiency_feedback.py'],online_qualified=False,
    hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}),indent=2)+'\n')
print(source)
