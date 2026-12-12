"""Describe only the new formal cohort, retaining failures and technical errors."""
import json
import os
from collections import defaultdict
from pathlib import Path

root = Path(os.environ['PYRUA_FORMAL_ROOT'])
rows = []
for path in sorted((root / 'development').glob('*.attempt.json')):
    row = json.loads(path.read_text())
    folder = Path(row['output'])
    receipt = folder / 'transport-report.json'
    if not receipt.exists():
        row['status'] = 'unfinished'
        rows.append(row)
        continue
    transport = json.loads(receipt.read_text())
    row['status'] = 'valid' if transport['transport_passed'] else 'technical_error'
    row['stop_reason'] = transport['stop_reason']
    wire = [json.loads(l) for l in (folder / 'requests.jsonl').open()]
    completed = [r for r in wire if r['event'] == 'response_completed']
    row['model_requests'] = transport['forwarded_attempts']
    row['usage_receipts'] = len(completed)
    row['tokens'] = {k: sum(r['usage'].get(k, 0) for r in completed) for k in ['input_tokens', 'output_tokens', 'total_tokens']}
    row['tokens']['cached_input_tokens'] = sum(r['usage'].get('input_tokens_details', {}).get('cached_tokens', 0) for r in completed)
    state_path = folder / 'episode/states.json'
    if state_path.exists():
        states = json.loads(state_path.read_text())['steps']
        row['official_success'] = bool(states[-1]['terminated'])
    else:
        row['status'] = 'technical_error'
    rows.append(row)
valid = [r for r in rows if r['status'] == 'valid']
pairs = defaultdict(dict)
for row in valid: pairs[(row['suite'], row['task'], row['seed'])][row['arm']] = row
complete = [p for p in pairs.values() if set(p) == {'A', 'B'}]
common = [p for p in complete if p['A']['official_success'] and p['B']['official_success']]
def totals(selected):
    return {arm: {'episodes': len(selected), 'model_requests': sum(p[arm]['model_requests'] for p in selected), **{k: sum(p[arm]['tokens'][k] for p in selected) for k in ['input_tokens', 'cached_input_tokens', 'output_tokens', 'total_tokens']}} for arm in ['A', 'B']}
report = {'scope': '8 tasks x 3 seeds, A/B only; acceptance/old diagnostic episodes excluded', 'planned_episodes': 48, 'observed_episodes': len(rows), 'valid_episodes': len(valid), 'technical_errors': sum(r['status'] == 'technical_error' for r in rows), 'unfinished': sum(r['status'] == 'unfinished' for r in rows), 'complete_pairs': len(complete), 'per_arm': {arm: {'valid_denominator': len([r for r in valid if r['arm'] == arm]), 'successes': sum(r['official_success'] for r in valid if r['arm'] == arm)} for arm in ['A', 'B']}, 'discordant_pairs': {'A_only': sum(p['A']['official_success'] and not p['B']['official_success'] for p in complete), 'B_only': sum(p['B']['official_success'] and not p['A']['official_success'] for p in complete)}, 'all_complete_pairs_cost': totals(complete), 'common_success_pairs_cost': totals(common), 'rows': rows, 'limitations': ['Small local cohort; no paper-wide success-rate equivalence claim', 'No measured monetary bill', 'Hardware and CPU SAM3 precision difference recorded in configuration']}
(root / 'formal-summary.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k not in {'rows', 'limitations'}}))
