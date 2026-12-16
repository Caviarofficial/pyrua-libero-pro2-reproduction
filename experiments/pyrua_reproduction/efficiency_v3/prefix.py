"""Move an explicitly declared user guide ahead of user observations."""
from copy import deepcopy
import hashlib
import json


def content_digest(content):
    canonical = json.dumps(content, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(canonical).hexdigest()


def developer_digests(history):
    result = []
    for item in history:
        if item.get('role') != 'developer':
            break
        result.append(content_digest(item['content']))
    return result


def move_guide(payload, guide, *, stable_developer_prefix, expected_developer=None):
    if not stable_developer_prefix:
        raise ValueError('Earlier developer messages have unverified stability')
    if payload.get('previous_response_id') or payload.get('conversation') or not guide:
        raise ValueError('Guide relocation requires complete independent history')
    moved = deepcopy(payload)
    history = moved['input']
    if not isinstance(history, list):
        raise ValueError('Expected full input list')
    if expected_developer is not None and developer_digests(history) != list(expected_developer):
        raise ValueError('Developer prefix differs from the attested layout')
    matches = []
    insertion = next(
        (index for index, item in enumerate(history) if item.get('role') != 'developer'),
        len(history),
    )
    for index, item in enumerate(history):
        content = item.get('content')
        if not isinstance(content, list):
            continue
        for part in content:
            text = part.get('text', '')
            if isinstance(text, str) and guide in text:
                if (item.get('role') != 'user' or part.get('type') != 'input_text'
                        or not text.startswith(guide) or text.count(guide) != 1):
                    raise ValueError('Guide has unexpected role or position')
                matches.append((index, content, part))
    if len(matches) != 1:
        raise ValueError('Expected exactly one guide')
    index, content, part = matches[0]
    rest = part['text'][len(guide):]
    if not rest:
        if index == insertion and len(content) == 1:
            return moved
        raise ValueError('Standalone guide has unexpected position')
    part['text'] = rest
    history.insert(insertion, {
        'type': 'message', 'role': 'user',
        'content': [{'type': 'input_text', 'text': guide}],
    })
    return moved
