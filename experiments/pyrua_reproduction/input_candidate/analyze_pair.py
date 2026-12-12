"""Inspect the actual captured wire bodies and completed usage receipts."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from .transform import transform_request
from .offline_acceptance import images, chains

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['PYRUA_STUDY_ROOT']) / os.environ.get('PYRUA_INPUT_PAIR_NAME', 'input-candidate-single-pair')
sys.path.insert(0, str(HERE.parent / 'v2'))
from accounting import episode
from episode_audit import audit


def read(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def run():
    result = {'outputs': {}, 'wire_checks': []}
    for arm in ['B', 'candidate']:
        folder = ROOT / arm
        result['outputs'][arm] = episode(folder)
        result['outputs'][arm]['semantic_audit'] = audit(folder, 'B')
        files = sorted((folder / 'wire-requests').glob('[0-9][0-9][0-9].json.gz'))
        assert len(files) == result['outputs'][arm]['model_request_attempts']
        for file in files:
            original = read(file)
            if arm == 'candidate':
                sent = read(file.with_name(file.name.replace('.json.gz', '.sent.json.gz')))
                text = (folder / 'actual-task-prompt.txt').read_text() if (folder / 'actual-task-prompt.txt').exists() else (folder / 'episode/prompt.txt').read_text()
                common = text.split('# Task card')[0]
                expected, _ = transform_request(original, common)
                assert sent == expected
                assert images(original) == images(sent)
                assert chains(original) == chains(sent)
                assert sum(part.get('text', '').count(common) for item in sent['input'] for part in item.get('content', [])) == 1
                assert {t['name'] for t in sent['tools'][0]['tools']} == {'python', 'finish'}
                assert sent['input'][next(i for i, m in enumerate(sent['input']) if m.get('role') != 'developer')]['content'][0]['text'] == common
                fields = {k: v for k, v in original.items() if k not in {'tools', 'input'}}
                assert fields == {k: v for k, v in sent.items() if k not in {'tools', 'input'}}
                result['wire_checks'].append({'request': file.stem, 'passed': True,
                    'original_sha256': hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest(),
                    'sent_sha256': hashlib.sha256(json.dumps(sent, sort_keys=True).encode()).hexdigest()})
    a, b = [result['outputs'][arm] for arm in ['B', 'candidate']]
    result['savings'] = {key: a[key] - b[key] for key in ['model_request_attempts', 'estimated_paper_usd']}
    result['savings']['tokens'] = {key: a['tokens'][key] - b['tokens'][key] for key in a['tokens']}
    result['initial_state'] = json.loads((ROOT / 'initial-state-pair.json').read_text())
    result['baseline_files_unchanged'] = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
        for p, h in json.loads((ROOT / 'plan.json').read_text())['baseline_source_hashes'].items())
    (ROOT / 'pair-report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k,v in result.items() if k != 'outputs'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
