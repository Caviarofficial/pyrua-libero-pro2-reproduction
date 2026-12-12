"""Register reviewed all-modality evidence for one extended catalogue row."""
import argparse
import json
from pathlib import Path

from plan import content_hash

REQUIREMENTS = ('official_rgb','depth_semantics','calibration','back_projection','actions_and_proprioception',
                'official_trigger_or_reset_event','frozen_host_tools')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('plan',type=Path)
    p.add_argument('mechanical_report',type=Path)
    p.add_argument('case_review',type=Path)
    p.add_argument('gate',type=Path)
    a=p.parse_args()
    report=json.loads(a.mechanical_report.read_text())
    review=json.loads(a.case_review.read_text())
    plan=json.loads(a.plan.read_text())
    sha=content_hash(a.plan)
    row=report['row']
    assert report['plan_sha256']==sha and row in plan['runs']
    assert review['reviewed_row']==row['id'] and review['mechanical_sha256']==content_hash(a.mechanical_report)
    assert all(review['checks'].get(k) is True for k in REQUIREMENTS)
    assert review['notes'].strip()
    r=report['result']
    if row['case_kind']=='dynamic':
        assert r['dynamic_trigger_observed'] and r['events']
    assert all(px<=32 and level<=1 for _,_,px,level in r['rgb_differences'])
    a.gate.parent.mkdir(exist_ok=True,parents=True)
    d=json.loads(a.gate.read_text()) if a.gate.exists() else dict(plan_sha256=sha,manifest_sha256=plan['task_manifest_sha256'],rows={})
    assert d['plan_sha256']==sha and d['manifest_sha256']==plan['task_manifest_sha256']
    key=row['id'].replace('/','--')
    evidence=a.gate.parent/(key+'-review.json')
    evidence.write_text(json.dumps(dict(review=review,report=report)))
    d['rows'][row['id']]=dict(initial_state=r['reset']['initial_state_fingerprint'],
        evidence=evidence.name,evidence_sha256=content_hash(evidence),scope='reviewed-extended-geometry')
    tmp=a.gate.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2)+'\n')
    tmp.replace(a.gate)

if __name__=='__main__':
    main()
