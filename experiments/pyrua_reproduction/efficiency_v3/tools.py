"""Keep only the capabilities explicitly declared by the current host."""


def select_tools(payload, namespace, required):
    if payload.get('tool_choice', 'auto') != 'auto' or payload.get('previous_response_id'):
        raise ValueError('Tool selection requires automatic choice and complete history')
    history = payload.get('input')
    if not isinstance(history, list):
        raise ValueError('Missing full history')
    for item in history:
        if item.get('type') == 'function_call' and (
            item.get('name') not in required or item.get('namespace') not in (None, namespace)
        ):
            raise ValueError('History depends on a tool outside the capability declaration')
    matches = [tool for tool in payload['tools']
               if tool.get('type') == 'namespace' and tool.get('name') == namespace]
    if len(matches) != 1:
        raise ValueError('Ambiguous tool namespace')
    tool = matches[0]
    selected = [item for item in tool['tools'] if item.get('name') in required]
    if sorted(item['name'] for item in selected) != sorted(required):
        raise ValueError('Missing or duplicated required tool')
    return {**payload, 'tools': [{**tool, 'tools': selected}]}
