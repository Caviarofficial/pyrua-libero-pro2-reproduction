"""Pure transformation of full Responses requests. No network or robot imports."""
from copy import deepcopy
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def transform_request(payload, common_prompt):
    if payload.get('previous_response_id') or not isinstance(payload.get('input'), list):
        raise ValueError('A complete input history is required')
    if not common_prompt or '# Task card' in common_prompt:
        raise ValueError('Invalid common prompt')
    result = deepcopy(payload)
    namespaces = [t for t in result.get('tools', [])
                  if t.get('type') == 'namespace' and t.get('name') == 'mcp__pyrualean']
    if len(namespaces) != 1:
        raise ValueError('Expected one PyRUA namespace')
    namespace = namespaces[0]
    selected = [t for t in namespace.get('tools', []) if t.get('name') in {'python', 'finish'}]
    if sorted(t.get('name') for t in selected) != ['finish', 'python']:
        raise ValueError('Expected unique python and finish tools')
    namespace['tools'] = selected
    result['tools'] = [namespace]
    messages = result['input']
    matches = []
    for i, message in enumerate(messages):
        for j, part in enumerate(message.get('content', [])):
            text = part.get('text', '')
            if common_prompt in text:
                if message.get('role') != 'user' or text.count(common_prompt) != 1:
                    raise ValueError('Unexpected common prompt placement')
                matches.append((i, j))
    if len(matches) != 1:
        raise ValueError('Common prompt must occur exactly once')
    i, j = matches[0]
    part = messages[i]['content'][j]
    if part['text'] == common_prompt:
        # Idempotent for a previously transformed full history.
        if any(m.get('role') != 'developer' for m in messages[:i]):
            raise ValueError('Standalone prompt is behind dynamic input')
    else:
        if not part['text'].startswith(common_prompt):
            raise ValueError('Prompt has unexpected leading content')
        part['text'] = part['text'][len(common_prompt):]
        index = next((k for k, m in enumerate(messages) if m.get('role') != 'developer'), len(messages))
        messages.insert(index, {'type': 'message', 'role': 'user',
                                'content': [{'type': 'input_text', 'text': common_prompt}]})
    return result, {'original_sha256': digest(payload), 'candidate_sha256': digest(result),
                    'tools_sha256': digest(result['tools']),
                    'common_sha256': hashlib.sha256(common_prompt.encode()).hexdigest()}
