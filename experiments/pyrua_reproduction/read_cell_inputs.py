"""Read actual tool-input blocks from full rollouts, not clipped event previews."""
import base64
import hashlib
import io
import json
import os
import shutil
from pathlib import Path


def cell_inputs(directory):
    from PIL import Image
    result = json.loads((directory / 'result.json').read_text())
    root = Path(os.environ.get('PYRUA_STUDY_ROOT', directory.parent.parent))
    preserved = root / 'rollout-evidence' / directory.name
    sources = sorted(preserved.glob('*.jsonl'))
    if not sources:
        home = Path(os.environ.get('CODEX_HOME', '/tmp/pyrua-execution-codex-home'))
        ids = result['generation']['thread_ids']
        originals = sorted(p for p in (home / 'sessions').rglob('*.jsonl')
                           if any(identifier in p.name for identifier in ids))
        if not originals:
            raise ValueError('No complete rollout available to audit actual camera delivery')
        preserved.mkdir(parents=True)
        for source in originals:
            shutil.copyfile(source, preserved / source.name)
        sources = sorted(preserved.glob('*.jsonl'))
    calls = []
    outputs = {}
    for source in sources:
        for line in source.open():
            event = json.loads(line)
            if event.get('type') != 'response_item':
                continue
            payload = event['payload']
            if payload.get('type') == 'function_call' and payload.get('name') == 'python':
                arguments = json.loads(payload['arguments'])
                calls.append((payload['call_id'], arguments['code']))
            elif payload.get('type') == 'function_call_output':
                outputs[payload['call_id']] = payload['output']
    receipts = []
    for index, (identifier, code) in enumerate(calls, start=1):
        expected = directory / 'workspace' / f'cell_{index:03d}.py'
        if expected.read_bytes().decode('utf-8') != code:
            raise ValueError(f'Rollout/code alignment differs for {directory.name}/cell{index}')
        blocks = outputs[identifier]
        if not isinstance(blocks, list):
            raise ValueError('Tool output is not a typed input-block list')
        feedback = None
        images = []
        for block in blocks:
            if block.get('type') == 'input_text':
                try:
                    value = json.loads(block['text'])
                except (ValueError, TypeError):
                    continue
                if isinstance(value, dict) and 'cell' in value:
                    feedback = value
            elif block.get('type') == 'input_image':
                uri = block['image_url']
                if not isinstance(uri, str) or ';base64,' not in uri:
                    raise ValueError('Image is not an inline payload; explicit review required')
                raw = base64.b64decode(uri.split(';base64,', 1)[1], validate=True)
                with Image.open(io.BytesIO(raw)) as image:
                    size = list(image.size)
                    image.verify()
                images.append({'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
                               'size': size, 'verified_image_encoding': True})
        if feedback is None:
            raise ValueError('Missing cell feedback in actual input blocks')
        receipts.append({'cell': index, 'call_id': identifier, 'feedback': feedback,
                         'images': images, 'code_sha256': hashlib.sha256(code.encode()).hexdigest()})
    if len(receipts) != result['generation']['tool_calls'].get('python', 0):
        raise ValueError('Actual input/cell generation count differs')
    return receipts
