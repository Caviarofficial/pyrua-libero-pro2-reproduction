"""Inventory recorded message types before the first generation's usage receipt."""
import collections
import json
import os
from pathlib import Path

root = Path(os.environ['PYRUA_STUDY_ROOT'])
audits = json.loads((root / 'development-usage-audit.json').read_text())
reports = []
for audit in audits:
    if audit['status'] != 'verified':
        continue
    roles = collections.Counter()
    content_types = collections.Counter()
    text_chars = 0
    embedded_image_text_markers = 0
    for source in audit['rollout_sources_sha256']:
        for line in Path(source).open():
            event = json.loads(line)
            if event.get('type') == 'token_usage_record':
                break
            payload = event.get('payload', {})
            if event.get('type') != 'response_item' or payload.get('type') != 'message':
                continue
            role = payload.get('role')
            if role not in ['developer', 'system', 'user']:
                continue
            roles[role] += 1
            for block in payload.get('content', []):
                content_types[block['type']] += 1
                text = block.get('text', '')
                text_chars += len(text)
                embedded_image_text_markers += text.count('data:image/')
    reports.append({'episode': audit['episode'], 'arm': audit['arm'],
                    'recorded_initial_message_roles': dict(roles),
                    'recorded_initial_content_types': dict(content_types),
                    'text_chars': text_chars,
                    'image_data_uri_markers_in_text': embedded_image_text_markers,
                    'rollout_sources_sha256': audit['rollout_sources_sha256'],
                    'scope': 'Recorded messages before first usage receipt; not every provider-side hidden input.'})
(root / 'development-initial-input-audit.json').write_text(json.dumps(reports, indent=2) + '\n')
print(json.dumps({'episodes': len(reports), 'typed_initial_images_by_arm': {
    arm: sorted({r['recorded_initial_content_types'].get('input_image', 0)
                 for r in reports if r['arm'] == arm}) for arm in ['A', 'B']}}))
