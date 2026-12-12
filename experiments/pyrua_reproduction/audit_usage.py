"""Reconstruct usage from unique response receipts in study-owned Codex rollouts.

Counts are usage-bearing responses, not every attempted network request. Failed
requests without usage cannot be recovered from these receipts alone.
"""
import collections
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(os.environ['PYRUA_STUDY_ROOT'])
SESSIONS = Path('/tmp/pyrua-execution-codex-home/sessions')
rows = json.loads((ROOT / 'development-summary.json').read_text())
index = list(SESSIONS.rglob('*.jsonl')) + list((ROOT / 'rollout-evidence').rglob('*.jsonl'))
target = ROOT / 'usage-audits'
target.mkdir(exist_ok=True)
reports = []
for row in rows:
    if row['status'] != 'finished':
        continue
    episode = Path(row['episode'])
    if row['arm'] == 'B':
        result = json.loads((episode / 'result.json').read_text())
        ids = result['generation']['thread_ids']
    else:
        stream = next(episode.glob('*.stream.jsonl'))
        events = [json.loads(line) for line in stream.read_text().splitlines()]
        ids = sorted({e['payload']['thread_id'] for e in events
                      if isinstance(e.get('payload'), dict) and e['payload'].get('thread_id')})
    source_paths = list({p.name: p for p in index if any(i in p.name for i in ids)}.values())
    if not source_paths:
        reports.append({'episode': str(episode), 'status': 'missing_rollout'})
        continue
    receipts = {}
    sources = {}
    for path in source_paths:
        preserved = ROOT / 'rollout-evidence' / episode.name / path.name
        preserved.parent.mkdir(parents=True, exist_ok=True)
        if not preserved.exists():
            shutil.copyfile(path, preserved)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashlib.sha256(preserved.read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Preserved completed rollout differs: {path}')
        path = preserved
        sources[str(path)] = checksum
        for line in path.open():
            event = json.loads(line)
            if event.get('type') != 'token_usage_record':
                continue
            payload = event['payload']
            response = payload['response_id']
            receipt = {'response_id': response, 'thread_id': payload['thread_id'],
                       'turn_id': payload['turn_id'], 'usage': payload['usage']}
            if response in receipts and receipts[response] != receipt:
                raise ValueError(f'Conflicting usage receipt: {response}')
            receipts[response] = receipt
    totals = collections.Counter()
    for receipt in receipts.values():
        totals.update(receipt['usage'])
    for key in ['input_tokens', 'cached_input_tokens', 'output_tokens']:
        if row[key] is not None and totals[key] != row[key]:
            raise ValueError(f'Reconstructed usage differs: {episode.name}/{key}')
    record_path = target / (episode.name + '.receipts.jsonl')
    record_path.write_text(''.join(json.dumps(r) + '\n' for r in receipts.values()))
    reports.append({'episode': str(episode), 'arm': row['arm'], 'status': 'verified',
                    'usage_bearing_responses': len(receipts), 'totals': dict(totals),
                    'matches_episode_totals': True, 'rollout_sources_sha256': sources,
                    'receipt_file': str(record_path),
                    'request_count_scope': 'Unique completed responses with usage; not failed requests without receipts'})
(ROOT / 'development-usage-audit.json').write_text(json.dumps(reports, indent=2) + '\n')
print(json.dumps({'verified_episodes': sum(r['status'] == 'verified' for r in reports),
                  'missing_rollouts': sum(r['status'] == 'missing_rollout' for r in reports)}))
