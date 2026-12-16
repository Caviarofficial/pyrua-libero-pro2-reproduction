"""Compare committed TP attempts with the same official slots in public original B."""
import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.pyrua_reproduction.efficiency_v3.batch import attempt_spend
from experiments.pyrua_reproduction.efficiency_v3.score import classify_attempt, pair_summary
from prepare import slots


def summarize(run):
    originals = json.loads((Path(__file__).resolve().parent/'original-b-summary.json').read_text())
    assert len(originals) == 68
    matches, detail = [], []
    phases = {'B': Counter(), 'TP': Counter()}
    for job in slots():
        slot = job['slot']
        frozen = originals[slot['slot']]
        dirs = list((run/job['id']).glob('attempt-*.accepted'))
        if len(dirs) > 1:
            raise ValueError(f"Duplicate accepted attempt: {job['id']}")
        candidate = classify_attempt(dirs[0]/'run', slot) if dirs else None
        if candidate:
            phases['B'].update(frozen['phases'])
            phases['TP'].update(candidate['phases'])
            matches.append((frozen, candidate))
        detail.append({'job':job['id'], 'slot':slot['slot'], 'B':frozen, 'TP':candidate})
    attempts = [dict(path=str(p), **vars(attempt_spend(p))) for p in sorted(run.glob('*/attempt-*'))
                if p.suffix != '.accepted']
    return dict(planned=68, comparison=pair_summary(matches, arms=('B','TP')),
                phases=phases, other_attempts=attempts, slots=detail)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.run), indent=2, ensure_ascii=False)+'\n')
