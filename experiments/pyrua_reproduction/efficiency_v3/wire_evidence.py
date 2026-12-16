"""Summarize Responses requests without persisting prompts, image bytes or paths."""
import hashlib

from .prefix import content_digest


def body_digest(data):
    return hashlib.sha256(data).hexdigest()


def request_summary(payload, *, guide=None):
    if not isinstance(payload, dict):
        return {'shape': 'unsupported'}
    history = payload.get('input')
    tools = payload.get('tools') or []
    fields = {
        'model': payload.get('model'),
        'reasoning_effort': (payload.get('reasoning') or {}).get('effort'),
        'tools_sha256': content_digest(tools),
        'instructions_sha256': content_digest(payload.get('instructions')),
        'tool_names': [
            {'namespace': tool.get('name'), 'members': [fn.get('name') for fn in tool.get('tools', [])]}
            if tool.get('type') == 'namespace' else {'type': tool.get('type'), 'name': tool.get('name')}
            for tool in tools if isinstance(tool, dict)
        ],
        'full_history': isinstance(history, list) and not payload.get('previous_response_id'),
        'cache_key_sha256': content_digest(payload['prompt_cache_key']) if 'prompt_cache_key' in payload else None,
    }
    if not isinstance(history, list):
        return fields
    before_dynamic = []
    leading_developer = True
    ordered = []
    images = []
    guide_positions = []
    calls = []
    for index, item in enumerate(history):
        if not isinstance(item, dict):
            continue
        kind = item.get('type')
        role = item.get('role')
        ordered.append([kind, role])
        if kind in {'function_call', 'function_call_output'}:
            calls.append([kind, content_digest(item.get('call_id'))])
        if leading_developer and role == 'developer':
            before_dynamic.append(content_digest(item.get('content')))
        else:
            leading_developer = False
        for content_index, part in enumerate(item.get('content') or item.get('output') or []):
            if not isinstance(part, dict):
                continue
            if part.get('type') == 'input_image':
                # Record payload digest and relative ordering, not base64,
                # signed remote URLs, file IDs or mount paths.
                images.append([index, content_index, content_digest(part)])
            value = part.get('text')
            if guide and isinstance(value, str) and guide in value:
                guide_positions.append([index, content_index, value == guide])
    fields.update(
        developer_prefix_digests=before_dynamic,
        input_kinds=ordered,
        image_positions=images,
        guide_positions=guide_positions,
        guide_digest=content_digest(guide) if guide else None,
        tool_call_chain=calls,
    )
    return fields
