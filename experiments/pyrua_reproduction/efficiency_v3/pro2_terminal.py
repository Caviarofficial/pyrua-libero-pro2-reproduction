"""Bind official direct-session step receipts to the exact dispatched request."""
from urllib.parse import urlsplit

from .terminal import TerminalReceipt


def bind_steps(remote, closure):
    """Install on the candidate's already reset and exclusively owned session."""
    session = remote.session_id
    episode = remote.episode_id
    if (episode, session) != (closure.gate.episode, closure.gate.session):
        raise ValueError('Closure scope differs from the official session')
    post = remote._transport.post_idempotent
    path_expected = f'/v1/sessions/{session}/step'

    def step_post(path, body):
        response = post(path, body)
        if urlsplit(path).path != path_expected:
            return response
        try:
            valid = (
                response['session_id'] == session
                and body['episode_id'] == response['episode_id'] == episode
                and body['request_id'] == response['request_id']
                and response['step_index'] == body['expected_step_index']
                and response['next_step_index'] == body['expected_step_index'] + 1
                and all(type(response[key]) is bool for key in ('terminated', 'truncated', 'success'))
            )
            if not valid:
                closure.fault()
                return response
            receipt = TerminalReceipt(
                episode, session, response['request_id'], response['next_step_index'],
                response['terminated'], response['truncated'], response['success'],
            )
            closure.observation(receipt, expected_request=body['request_id'])
        except KeyError:
            closure.fault()
        return response

    remote._transport.post_idempotent = step_post
