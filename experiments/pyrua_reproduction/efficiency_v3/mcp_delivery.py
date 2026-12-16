"""Bind each tool delivery to its original MCP request, including queued calls."""
import asyncio
import json


async def send_error(send, request_id, code, message, *, status=200):
    data = json.dumps({'jsonrpc': '2.0', 'id': request_id,
                       'error': {'code': code, 'message': message}}).encode()
    await send({'type': 'http.response.start', 'status': status,
                'headers': [(b'content-type', b'application/json'),
                            (b'content-length', str(len(data)).encode())]})
    await send({'type': 'http.response.body', 'body': data})


def watch_tool_delivery(app, closure, *, max_body=16 * 1024 * 1024):
    serial = asyncio.Lock()

    async def watched(scope, receive, send):
        if scope['type'] != 'http' or scope.get('method') != 'POST':
            return await app(scope, receive, send)
        request = bytearray()
        while True:
            packet = await receive()
            if packet['type'] == 'http.disconnect':
                return
            request.extend(packet.get('body', b''))
            if len(request) > max_body:
                await send_error(send, None, -32600, 'MCP request too large', status=413)
                return
            if not packet.get('more_body'):
                break
        sent = False

        async def replay_request():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {'type': 'http.request', 'body': bytes(request), 'more_body': False}

        try:
            payload = json.loads(request)
        except (ValueError, UnicodeError):
            return await app(scope, replay_request, send)
        if isinstance(payload, list):
            await send_error(send, None, -32600, 'Send individual MCP requests')
            return
        if not isinstance(payload, dict) or payload.get('method') != 'tools/call':
            return await app(scope, replay_request, send)
        request_id = payload.get('id')
        if request_id is None:
            await send_error(send, None, -32600, 'Tool calls require an ID')
            return
        if not closure.tool_waiting():
            await send_error(send, request_id, -32000, 'Episode already ended')
            return
        try:
            async with serial:
                token = closure.tool_started()
                if token is None:
                    closure.record({'event': 'terminal_tool_denied', 'rpc_id': request_id})
                    await send_error(send, request_id, -32000, 'Episode already ended')
                    return
                delivered = False
                rpc_status = None
                response_complete = False
                response = bytearray()

                async def send_response(message):
                    nonlocal rpc_status, response_complete
                    await send(message)
                    if message['type'] == 'http.response.start':
                        rpc_status = message['status']
                    if message['type'] == 'http.response.body':
                        response.extend(message.get('body', b'')[:max_body + 1 - len(response)])
                        response_complete = not message.get('more_body')

                try:
                    await app(scope, replay_request, send_response)
                    if rpc_status == 200 and response_complete and len(response) <= max_body:
                        try:
                            reply = json.loads(response)
                        except (ValueError, UnicodeError):
                            return
                        delivered = (isinstance(reply, dict) and reply.get('id') == request_id
                                     and 'result' in reply)
                finally:
                    closure.tool_finished(token, request_id, delivered=delivered)
        finally:
            closure.tool_unqueued()

    return watched
