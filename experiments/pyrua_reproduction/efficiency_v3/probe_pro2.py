"""Open independent official sessions and check the candidate receipt adapter."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from .closure import EpisodeClosure
from .pro2_terminal import bind_steps
from .terminal import Phase


def probe(server, max_steps):
    import numpy as np
    from libero_remote import RemoteLiberoEnv

    events = []
    with RemoteLiberoEnv(server, timeout=45) as remote:
        _, _ = remote.reset(suite='libero_spatial', task_id=8, seed=142, init_state_id=0,
                            variant='BASE', control_mode='relative', max_steps=max_steps,
                            camera_height=1024, camera_width=1024)
        closure = EpisodeClosure(remote.episode_id, remote.session_id, events.append)
        bind_steps(remote, closure)
        token = closure.tool_started()
        _, _, terminated, truncated, info = remote.step(np.zeros(7, dtype='float32'))
        expected = Phase.TERMINAL_LATCHED if terminated or truncated else Phase.RUNNING
        if closure.gate.phase is not expected:
            raise RuntimeError(f'Unexpected state {closure.gate.phase.name}')
        closure.tool_finished(token, 'fixed-action-fixture', delivered=True)
        result = {
            'max_steps': max_steps, 'terminated': terminated, 'truncated': truncated,
            'success': info['success'], 'phase': closure.gate.phase.name, 'events': events,
        }
        if closure.gate.receipt:
            # This probe checks only the official RPC fields. The independent
            # socket fixture covers owned planner exit and final archive.
            official = remote.result()
            receipt = closure.gate.receipt
            result['official_matches'] = (
                official['last_request_id'] == receipt.request
                and official['episode_id'] == receipt.episode
                and official['session_id'] == receipt.session
                and official['step_count'] == receipt.step
                and official['terminated'] == receipt.terminated
                and official['truncated'] == receipt.truncated
                and official['success'] == receipt.success
            )
            if not result['official_matches']:
                raise RuntimeError('Official terminal receipt mismatch')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    target = urlsplit(args.server)
    if target.scheme != 'http' or target.hostname not in {'127.0.0.1', 'localhost'}:
        parser.error('Expected a local official HTTP server')
    rows = [probe(args.server, steps) for steps in (1, 2)]
    if not rows[0]['truncated'] or rows[1]['terminated'] or rows[1]['truncated']:
        raise RuntimeError('Fixture must exercise both truncation and continuation')
    with args.output.open('x') as output:
        json.dump(rows, output, ensure_ascii=False, indent=2)
    print(json.dumps(rows))


if __name__ == '__main__':
    main()
