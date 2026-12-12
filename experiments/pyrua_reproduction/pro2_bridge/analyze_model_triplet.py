"""Align interventions, original PyRUA cells, observation delivery and usage."""
import argparse
import base64
from collections import Counter
from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v2'))
from accounting import call_cost


def json_lines(path):
    if path.exists():
        return [json.loads(line) for line in path.open()]


def read_case(folder):
    episode = folder / 'episode'
    result = json.loads((episode / 'result.json').read_text())
    events = json_lines(episode / 'pro2-events.jsonl') or []
    observations = [e for e in events if e['event'] == 'observation']
    audit = next((e['audit'] for e in reversed(observations) if e['audit']), {})
    trigger = audit.get('trigger_step')
    live_events = audit.get('events', [])
    terminal = next((e for e in reversed(events)
                     if e['event'] in ('official_outcome', 'official_nonterminal_stop')), None)
    requests = json_lines(folder / 'requests.jsonl') or []
    receipts = [r for r in requests if r['event'] == 'response_completed']
    input_ids = {key for receipt in receipts
                 for key, attr in receipt.get('usage', {}).get('attribution', {}).get('items', {}).items()
                 if attr.get('input_tokens', 0)}
    admitted = [r for r in requests if r['event'] == 'request_admitted']
    by_image = {}
    for e in observations:
        for camera, digest in e['images'].items():
            by_image.setdefault(digest, []).append({
                'step': e['step'], 'frame': e['frames'][camera.replace('_image', '_calibration_depth')],
                'time': e['time_unix'], 'camera': camera,
            })
    cells = {}
    for path in (folder / 'rollout-evidence').rglob('*.jsonl'):
        for row in json_lines(path):
            item = row.get('payload', {})
            if row['type'] != 'response_item':
                continue
            timestamp = datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00')).timestamp()
            if item.get('type') == 'function_call' and item.get('name') == 'python':
                args = item.get('arguments', {})
                args = json.loads(args) if isinstance(args, str) else args
                cells[item['call_id']] = {'time': timestamp, 'code': args.get('code', ''), 'images': []}
            elif item.get('type') == 'function_call_output' and item.get('call_id') in cells:
                cell = cells[item['call_id']]
                cell['done_time'] = timestamp
                cell['delivered_to_model'] = item.get('id') in input_ids
                for block in item.get('output', []):
                    if not isinstance(block, dict) or block.get('type') != 'input_image':
                        continue
                    blob = base64.b64decode(block['image_url'].split(',', 1)[1])
                    with Image.open(BytesIO(blob)) as image:
                        pixels = np.asarray(image.convert('RGB'))
                    candidates = []
                    for raster in (pixels, pixels[::-1]):
                        key = hashlib.sha256(np.ascontiguousarray(raster).tobytes()).hexdigest()
                        candidates = [r for r in by_image.get(key, []) if r['time'] <= timestamp+.1]
                        if candidates:
                            break
                    cell['images'].append(max(candidates, key=lambda r: r['time']) if candidates else None)
    ordered = sorted(cells.values(), key=lambda c: c['time'])
    stateful = {'move_to', 'move_pose', 'rotate_wrist', 'rotate_pitch',
                'set_gripper', 'release', 'pi0_pick', 'pi0_doubled'}
    ledger = json_lines(episode / 'calls.jsonl') or []
    for cell in ordered:
        cell['actions'] = [{'tool': e['tool'], 'kwargs': e['kwargs'], 'ok': e['ok'],
                            'steps': e['env_steps'], 'summary': e.get('summary')}
                           for e in ledger
                           if cell['time'] <= e['started_at'] <= cell.get('done_time', cell['time'])
                           and e['tool'] in stateful]
    costs = [call_cost(r.get('usage')) for r in receipts]
    costs = [c for c in costs if c.get('complete')]
    tokens = {k: sum(c[k] for c in costs) for k in (
        'input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens')}
    return {
        'status': result['status'], 'error': result.get('error'),
        'success': result.get('environment_success'),
        'model_requests': len(admitted), 'complete_usage_receipts': len(costs), **tokens,
        'official_result': terminal, 'initial': observations[0]['reproducibility'] if observations else None,
        'trigger_step': trigger, 'audit_events': live_events, 'cells': ordered,
        'primitive_counts': dict(Counter(e['tool'] for e in ledger)),
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    args = p.parse_args()
    report = {a: read_case(args.root / a) for a in ('BASE', 'D07', 'D10')}
    (args.root / 'analyzed.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for case, r in report.items():
        print(case, {k: v for k, v in r.items() if k not in {'cells', 'initial'}})
        for i, c in enumerate(r['cells'], 1):
            print(i, 'images', [(im['step'], im['frame'], im['camera']) if im else None
                                for im in c['images']], 'input', c.get('delivered_to_model'),
                  'actions', [a['tool'] for a in c['actions']])
