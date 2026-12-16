"""Audit pure transforms on partial reconstructions, never on a live provider."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path

from .prefix import move_guide
from .replay import read
from .tools import select_tools


def audit_episode(entry, definitions):
    path = Path(entry['episode'])
    guide = (path / 'prompt.txt').read_text().split('# Task card', 1)[0]
    items = {}
    for trace in sorted((path.parent / 'rollout-evidence').rglob('*.jsonl')):
        for row in read(trace):
            item = row.get('payload', {})
            if row['type'] == 'response_item' and item.get('id'):
                items[item['id']] = item
    for row in read(path.parent / 'requests.jsonl'):
        if row['event'] != 'response_completed':
            continue
        ids = {
            key for key, data in row['usage']['attribution']['items'].items()
            if data.get('input_tokens', 0) and not data.get('output_tokens', 0)
        }
        result = {'episode': entry['episode_id'], 'request': row['index'],
                  'evidence': 'partial_reconstruction', 'tools': 'unknown',
                  'guide': 'unknown', 'combined': 'unknown', 'live_prefix': 'unverified', 'note': ''}
        if not ids <= items.keys():
            result['note'] = 'missing_rollout_items'
            yield result
            continue
        history = [value for key, value in items.items() if key in ids]
        payload = {'tools': definitions + [{'type': 'function', 'name': 'synthetic_extra'}],
                   'input': history}
        try:
            tools_candidate = select_tools(payload, 'mcp__pyrualean', {'python', 'finish'})
            assert tools_candidate['tools'] == definitions and tools_candidate['input'] == history
            result['tools'] = 'pass'
        except ValueError:
            result['tools'] = 'unsupported'
        try:
            # Exercise the transform in isolation. Archived developer paths
            # cannot attest actual cross-session prefix stability.
            candidate = move_guide(payload, guide, stable_developer_prefix=True)
            assert candidate['tools'] == payload['tools']
            restored = deepcopy(candidate['input'])
            head = next(i for i, item in enumerate(restored) if item.get('role') != 'developer')
            assert restored.pop(head)['content'][0]['text'] == guide
            original_text = next(part for item in history for part in item.get('content', [])
                                 if part.get('text', '').startswith(guide))
            target = next(part for item in restored for part in item.get('content', [])
                          if part.get('text') == original_text['text'][len(guide):])
            target['text'] = guide + target['text']
            assert history == restored
            assert move_guide(candidate, guide, stable_developer_prefix=True) == candidate
            result['guide'] = 'pass'
        except (ValueError, StopIteration):
            result['guide'] = 'unsupported'
        if result['tools'] == result['guide'] == 'pass':
            combined = move_guide(tools_candidate, guide, stable_developer_prefix=True)
            reverse = select_tools(candidate, 'mcp__pyrualean', {'python', 'finish'})
            assert combined == reverse
            result['combined'] = 'pass'
        yield result


def run(output):
    root = Path(__file__).resolve().parents[3] / 'reports'
    reports = root / 'pyrua-pro2-plan'
    definitions = json.loads((root / 'pyrua-input-efficiency/candidate-tools.json').read_text())
    entries = list(read(reports / 'improvement/132动作证据时间线.jsonl'))[1:]
    rows = [result for entry in entries for result in audit_episode(entry, definitions)]
    assert len(rows) == 1218
    if output is not None:
        write_rows(output, rows)
    print(Counter((row['tools'], row['guide'], row['combined'], row['note']) for row in rows))


def write_rows(output, rows):
    with output.open('x', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run(args.output)


if __name__ == '__main__':
    main()
