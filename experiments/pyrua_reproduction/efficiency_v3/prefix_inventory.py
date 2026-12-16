"""Locate the first differing prompt region using archived first-turn histories."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from .replay import read


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def first_request(episode):
    requests = read(episode.parent / 'requests.jsonl')
    admitted = next(row for row in requests if row['event'] == 'request_admitted')
    response = next(row for row in requests if row['event'] == 'response_completed')
    wanted = {key for key, value in response['usage']['attribution']['items'].items()
              if value.get('input_tokens', 0) and not value.get('output_tokens', 0)}
    items = {}
    for file in sorted((episode.parent / 'rollout-evidence').rglob('*.jsonl')):
        for row in read(file):
            if row['type'] == 'response_item':
                payload = row.get('payload', {})
                if payload.get('id') in wanted:
                    items[payload['id']] = payload
            if len(items) == len(wanted):
                break
        if len(items) == len(wanted):
            break
    if set(items) != wanted:
        raise ValueError('Incomplete first request reconstruction')
    return admitted, response['usage'], list(items.values())


def inventory():
    root = Path(__file__).resolve().parents[3] / 'reports/pyrua-pro2-plan'
    archive = list(read(root / 'improvement/132动作证据时间线.jsonl'))[1:]
    rows = []
    for entry in archive:
        episode = Path(entry['episode'])
        prompt = (episode / 'prompt.txt').read_text().split('# Task card', 1)[0]
        admitted, usage, items = first_request(episode)
        developer = []
        for item in items:
            if item.get('role') != 'developer':
                break
            # Runtime IDs and server metadata do not represent model text.
            developer.append(item['content'])
        row = {
            'episode': entry['episode_id'], 'suite': entry['suite'], 'guide': digest(prompt),
            'tools': admitted['tools_sha256'], 'instructions': admitted['instructions_sha256'],
            'developer': digest(developer), 'developer_messages': len(developer),
            'first_cached_tokens': usage['input_tokens_details']['cached_tokens'],
        }
        rows.append(row)
    return rows


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['suite']].append(row)
    return {key: {'episodes': len(group), 'distinct_guide': len({r['guide'] for r in group}),
                  'distinct_tools': len({r['tools'] for r in group}),
                  'distinct_instructions': len({r['instructions'] for r in group}),
                  'distinct_developer_prefix': len({r['developer'] for r in group}),
                  'developer_message_counts': dict(Counter(r['developer_messages'] for r in group))}
            for key, group in sorted(groups.items())}


def main():
    root = Path(__file__).resolve().parents[3] / 'reports/pyrua-pro2-plan/efficiency-v3'
    rows = inventory()
    with (root / 'prefix-inventory.csv').open('x', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary(rows), indent=2))


if __name__ == '__main__':
    main()
