"""Check task/primitive termination separation across native simulated bodies."""
import argparse
import json
from pathlib import Path

from .closure import EpisodeClosure
from .task_events import TaskEvent, TaskEventAdapter
from .terminal import Phase


def qualify(body):
    import numpy as np
    import robosuite as suite

    env = suite.make('Lift', robots=body, seed=11, has_renderer=False,
                     has_offscreen_renderer=False, use_camera_obs=False)
    close = EpisodeClosure('lift-' + body, 'portable-fixture', lambda _: None)
    adapter = TaskEventAdapter(close, authority='task-controller')
    try:
        env.reset()
        joint = env.cube.joints[0]
        origin = np.array(env.sim.data.get_joint_qpos(joint), copy=True)
        observations = []
        for index, (scope, offset) in enumerate([
            ('navigation', 0.0), ('arm-primitive', .12), ('arm-primitive-return', 0.0),
        ]):
            pose = origin.copy()
            pose[2] += offset
            env.sim.data.set_joint_qpos(joint, pose)
            env.sim.forward()
            predicate = bool(env._check_success())
            request = f'primitive-{index}'
            event = TaskEvent('body-controller', scope, close.gate.episode, close.gate.session,
                              request, index, terminal=True, success=predicate)
            rejected = not adapter.observe(event, expected_request=request)
            # Native simulator advances a cycle after the primitive report.
            # The kinematic placement above constructs signals for this test.
            _, _, done, _ = env.step(np.zeros(env.action_dim))
            if not rejected or close.gate.phase is not Phase.RUNNING or done:
                raise RuntimeError('Primitive notification stopped an unfinished task')
            observations.append({'scope': scope, 'native_success': predicate,
                                 'planning_allowed': True, 'simulator_continued': True})
        if [x['native_success'] for x in observations] != [False, True, False]:
            raise RuntimeError(f'{body} native Lift predicate did not flip as intended')
        token = close.tool_started()
        task_end = TaskEvent('task-controller', 'task', close.gate.episode, close.gate.session,
                             'end', 3, terminal=False, truncated=True, success=False)
        if not adapter.observe(task_end, expected_request='end'):
            raise RuntimeError('Explicit task-level cutoff was ignored')
        close.tool_finished(token, 'terminal-tool', delivered=True)
        assert close.admission() == 'terminal'
        _, _, control_done, _ = env.step(np.zeros(env.action_dim))
        if control_done:
            raise RuntimeError('Policy closure affected the independent simulator control cycle')
        return {'body': body, 'native_action_dim': env.action_dim, 'observations': observations,
                'explicit_task_cutoff_blocks_planning': True, 'control_cycle_after_cutoff': True,
                'scope': 'native simulation with staged cube poses and injected controller events'}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bodies', nargs='+', default=['Panda', 'GR1FixedLowerBody', 'SpotWithArm', 'GR1'])
    args = parser.parse_args()
    results = []
    for body in args.bodies:
        results.append(qualify(body))
        print(body, 'passed', flush=True)
    with args.output.open('x') as target:
        json.dump(results, target, indent=2)


if __name__ == '__main__':
    main()
