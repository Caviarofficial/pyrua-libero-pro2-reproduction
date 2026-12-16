"""No-model termination portability fixtures on native RoboCasa task predicates."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from .closure import EpisodeClosure
from .task_events import TaskEvent, TaskEventAdapter
from .terminal import Phase


def qualify(name):
    from robocasa.utils.env_utils import create_env

    env = create_env(name, robots='PandaOmron', seed=11, split='target',
                     camera_names=['robot0_agentview_left', 'robot0_agentview_right'],
                     camera_depths=True)
    observed = []
    events = []
    close = EpisodeClosure(name, 'isolated-fixture', events.append)
    adapter = TaskEventAdapter(close, authority='task-controller')
    try:
        env.reset()
        if name == 'OpenDrawer':
            sequence = [('closed', 0.), ('opened', 1.), ('reclosed', 0.)]
            for label, fraction in sequence:
                env.drawer.set_door_state(fraction, fraction, env)
                env.sim.forward()
                observed.append((label, bool(env._check_success())))
        else:
            assert name == 'TurnOnMicrowave'
            geom = f'{env.microwave.name}_start_button'
            observed.append(('initial', bool(env._check_success())))
            for label, contact in [('contact', True), ('released', False)]:
                # Fixture input injection, not a claim of executing a trained policy.
                with patch.object(env, 'check_contact',
                                  side_effect=lambda gripper, name: contact and name == geom):
                    env.microwave.update_state(env)
                observed.append((label, bool(env._check_success())))
        if not any(success for _, success in observed):
            raise ValueError(f'{name} fixture did not satisfy the native predicate')
        decisions = []
        for step, (label, success) in enumerate(observed):
            token = close.tool_started()
            request = str(step)
            false_latch = adapter.observe(
                TaskEvent('sensor-diagnostics', 'primitive', name, 'isolated-fixture',
                          request, step, terminal=success, success=success),
                expected_request=request,
            )
            close.tool_finished(token, f'tool-{step}', delivered=True)
            if false_latch or close.gate.phase is not Phase.RUNNING:
                raise RuntimeError('A native predicate or primitive event prematurely ended the task')
            decisions.append({'state': label, 'native_predicate': success, 'planning_allowed': True})
        # A separate controller supplies the final task-scoped confirmation.
        # Closing the drawer invalidates task success, so issue a fixture
        # truncation for that case and classify only the microwave as success.
        final_success = observed[-1][1]
        seq = len(observed)
        token = close.tool_started()
        request = f'terminal-{seq}'
        assert adapter.observe(TaskEvent(
            'task-controller', 'task', name, 'isolated-fixture', request, seq,
            terminal=final_success, truncated=not final_success, success=final_success,
        ), expected_request=request)
        close.tool_finished(token, 'terminal-tool', delivered=True)
        assert close.admission() == 'terminal' and close.gate.phase is Phase.TOOL_FLUSHED
        return {'task': name, 'body': 'PandaOmron', 'decisions': decisions,
                'final_success': final_success, 'events': events,
                'scope': 'native predicate with an injected task-controller terminal receipt'}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [qualify(name) for name in ('OpenDrawer', 'TurnOnMicrowave')]
    with args.output.open('x') as output:
        json.dump(rows, output, indent=2)
    for row in rows:
        print(row['task'], row['decisions'], row['final_success'], flush=True)


if __name__ == '__main__':
    main()
