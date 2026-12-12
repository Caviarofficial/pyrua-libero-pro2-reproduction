"""Combine evidence directories under one unchanged plan."""
import argparse
import json
from pathlib import Path
import shutil
from plan import content_hash


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('destination',type=Path)
    p.add_argument('sources',type=Path,nargs='+')
    args=p.parse_args()
    if args.destination.exists():
        raise SystemExit('Choose a new destination gate')
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    combined=None
    for i,src in enumerate(args.sources):
        data=json.loads(src.read_text())
        if combined is None:
            combined={**data,'rows':{}}
        assert (data['plan_sha256'],data['manifest_sha256'])==(combined['plan_sha256'],combined['manifest_sha256'])
        for key,row in data['rows'].items():
            previous=combined['rows'].get(key)
            if previous is not None:
                assert previous['initial_state']==row['initial_state']
                continue
            original=(src.parent/row['evidence']).resolve()
            original.relative_to(src.parent.resolve())
            assert content_hash(original)==row['evidence_sha256']
            dest=args.destination.parent/f'gate-evidence-{i}-{original.name}'
            if not dest.exists():
                shutil.copyfile(original,dest)
            assert content_hash(dest)==row['evidence_sha256']
            combined['rows'][key]={**row,'evidence':dest.name}
    args.destination.write_text(json.dumps(combined,indent=2)+'\n')
    print('Qualified rows:',len(combined['rows']))
