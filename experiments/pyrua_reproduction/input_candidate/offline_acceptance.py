"""Reconstruct historical full inputs and exercise the candidate without network."""
import base64
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from .transform import digest, transform_request

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/pyrua-input-efficiency/offline-acceptance'
BASELINE = ROOT / 'experiments/pyrua_reproduction/v2/request_guard.py'


def images(payload):
    found = []
    for item in payload['input']:
        content = item.get('content') or item.get('output') or []
        if isinstance(content, list):
            for part in content:
                if part.get('type') == 'input_image':
                    url = part['image_url']
                    data = base64.b64decode(url.split(',', 1)[1], validate=True)
                    found.append((hashlib.sha256(data).hexdigest(), part.get('detail')))
    return found


def chains(payload):
    return [item for item in payload['input']
            if item.get('type') in {'function_call', 'function_call_output'}]


def run():
    REPORT.mkdir(parents=True, exist_ok=True)
    original_hash = hashlib.sha256(BASELINE.read_bytes()).hexdigest()
    tools = json.loads((ROOT / 'reports/pyrua-input-efficiency/candidate-tools.json').read_text())
    episodes = [e for e in json.loads((ROOT / 'reports/pyrua-research-refresh-20261211/result-analysis.json').read_text())['episodes'] if e['arm'] == 'B']
    results = []
    common_hashes = set()
    total_images = 0
    for episode in episodes:
        folder = Path(episode['output'])
        common = (folder / 'actual-task-prompt.txt').read_text().split('# Task card')[0]
        common_hashes.add(hashlib.sha256(common.encode()).hexdigest())
        items = {}
        for trace in (folder / 'rollout-evidence').rglob('*.jsonl'):
            for line in trace.open():
                event = json.loads(line)
                item = event.get('payload', {})
                if event['type'] == 'response_item' and item.get('id'):
                    items[item['id']] = item
        events = [json.loads(line) for line in (folder / 'requests.jsonl').open()]
        admitted = {r['index']: r for r in events if r['event'] == 'request_admitted'}
        for receipt in [r for r in events if r['event'] == 'response_completed']:
            index = receipt['index']
            attribution = receipt['usage']['attribution']['items']
            ids = [key for key, value in attribution.items()
                   if value.get('input_tokens', 0) > 0 and value.get('output_tokens', 0) == 0]
            assert all(key in items for key in ids)
            # Attribution is a map, not a wire-order record. Restore rollout order.
            history = [deepcopy(item) for key, item in items.items() if key in ids]
            # These two fields were not archived; synthetic tool distractors test filtering.
            payload = {'model': admitted[index]['model'], 'reasoning': admitted[index]['reasoning'],
                       'parallel_tool_calls': admitted[index]['parallel_tool_calls'],
                       'instructions': 'UNRECORDED_REQUEST_INSTRUCTIONS',
                       'tools': [{'type': 'function', 'name': 'offline_distractor'}] + tools,
                       'input': history}
            before = digest(payload)
            candidate, audit = transform_request(payload, common)
            assert digest(payload) == before
            assert candidate['tools'] == tools
            assert sorted(t['name'] for t in candidate['tools'][0]['tools']) == ['finish', 'python']
            text_parts = [part.get('text', '') for item in candidate['input'] for part in item.get('content', [])]
            assert sum(text.count(common) for text in text_parts) == 1
            prompt_index = next(i for i, item in enumerate(candidate['input'])
                                if any(p.get('text') == common for p in item.get('content', [])))
            assert all(item.get('role') == 'developer' for item in candidate['input'][:prompt_index])
            assert images(payload) == images(candidate)
            assert chains(payload) == chains(candidate)
            # Reassemble the original prompt location and compare every input item.
            restored = deepcopy(candidate['input'])
            standalone = restored.pop(prompt_index)
            assert standalone['role'] == 'user'
            targets = [p for item in restored for p in item.get('content', [])
                       if p.get('text', '').startswith('# Task card')]
            assert len(targets) == 1
            targets[0]['text'] = common + targets[0]['text']
            assert restored == payload['input']
            second, _ = transform_request(candidate, common)
            assert second == candidate
            calls = [item['call_id'] for item in chains(candidate) if item['type'] == 'function_call']
            outputs = [item['call_id'] for item in chains(candidate) if item['type'] == 'function_call_output']
            assert Counter(calls) == Counter(outputs), (episode['index'], index)
            count = len(images(candidate))
            total_images += count
            results.append({'episode': episode['index'], 'request': index, 'passed': True,
                            'image_occurrences': count, 'completed_tool_pairs': len(calls), **audit})
    rejected = []
    for kind in ['duplicate', 'missing_finish', 'incremental']:
        broken = deepcopy(payload)
        if kind == 'duplicate':
            broken['input'].append({'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': common}]})
        elif kind == 'missing_finish':
            broken['tools'][-1]['tools'] = [t for t in broken['tools'][-1]['tools'] if t['name'] != 'finish']
        else:
            broken['previous_response_id'] = 'offline-example'
        try:
            transform_request(broken, common)
        except ValueError:
            rejected.append(kind)
    assert len(results) == 237 and len(common_hashes) == 1
    assert len(rejected) == 3
    assert hashlib.sha256(BASELINE.read_bytes()).hexdigest() == original_hash
    summary = {'episodes': len(episodes), 'requests': len(results), 'passed': sum(r['passed'] for r in results),
               'image_occurrences_checked': total_images, 'negative_cases_rejected': rejected,
               'baseline_guard_sha256': original_hash,
               'scope': 'Offline reconstructed requests. Input contents from rollout and usage attribution; wire order inferred from rollout. Tools namespace reconstructed from frozen source; other tools synthetic; request instructions unavailable. No exact original request-body hash claim.'}
    (REPORT / 'requests.json').write_text(json.dumps(results, indent=2))
    (REPORT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
