"""Reconcile planned Long runs with PyRUA and official server receipts."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil

from .analyze_model_triplet import call_cost, read_case
from .formal_matrix import freeze_check, load, save


def logs(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.startswith('{')]


def stamp(row):
    return datetime.fromisoformat(row['timestamp']).timestamp()


def verify_trigger(case, observations, result):
    trigger, events = result['trigger_step'], result['audit_events']
    audit = observations[-1]['audit']
    assert audit['case_id'].upper() == case
    if trigger is None:
        assert not events
        return None
    assert case != 'BASE' and 0 <= trigger < observations[-1]['step']
    event_name = {'D07': 'dynamic_camera_offset', 'D10': 'frame_freeze'}[case]
    assert [entry['step'] for entry in events if entry['event'] == event_name] == [trigger]
    duration = audit['event_duration_steps']
    if case == 'D10':
        before = observations[trigger]
        end = min(trigger + duration + 1, len(observations))
        assert duration == 24
        for obs in observations[trigger + 1:end]:
            assert obs['frames'] == before['frames'] and obs['images'] == before['images']
        if end < len(observations):
            assert set(observations[end]['frames'].values()) == {end - 1}
    else:
        assert set(observations[trigger + 1]['frames'].values()) == {trigger}
    return trigger


def audit_case(root, row, server):
    case, seed, task = (row[k] for k in ('case_id', 'seed', 'base_task_id'))
    folder = root / f't{task}' / f's{seed}' / case
    episode = folder / 'episode'
    launch = load(folder / 'launch.json')
    assert {k: launch[k] for k in ('arm', 'suite', 'task', 'seed', 'model', 'reasoning',
                                    'model_call_limit', 'wall_clock_s', 'vla_rng_reset')} == {
        'arm': 'B', 'suite': row['suite'], 'task': task, 'seed': seed, 'model': 'gpt-6-astra',
        'reasoning': 'high', 'model_call_limit': 40, 'wall_clock_s': 7200, 'vla_rng_reset': False,
    }
    vla = logs(folder / 'native-vla-rng.jsonl')
    assert sum(row['event'] == 'ready' for row in vla) == 1
    assert all('matched_ordinal' not in row for row in vla)
    transport = load(folder / 'transport-report.json')
    assert transport['transport_passed'] and transport['forwarded_attempts'] == transport['completed_receipts']
    reqs = logs(folder / 'requests.jsonl')
    admissions = [req for req in reqs if req['event'] == 'request_admitted']
    receipts = [req for req in reqs if req['event'] == 'response_completed']
    usage = [call_cost(req['usage']) for req in receipts]
    assert len(admissions) == len(usage) == transport['forwarded_attempts']
    assert all(req['model'] == launch['model'] for req in admissions)
    assert usage and all(item['complete'] for item in usage)

    raw = logs(episode / 'pro2-events.jsonl')
    boot = raw[0]
    assert boot['event'] == 'episode_configuration' and boot['prefix_steps'] == 0
    assert not any(entry['event'] == 'shared_prefix_accepted' for entry in raw)
    expected = dict(suite=row['suite'], task_id=task, seed=seed, init_state_id=row['init_state_id'],
                    variant=case, max_steps=row['max_steps'], control_mode='relative',
                    native_policy_inputs=True, camera_height=1024, camera_width=1024, official_goal_audit=True)
    assert all(boot[k] == value for k, value in expected.items())
    observations = [event for event in raw if event['event'] == 'observation']
    assert observations[0]['reproducibility']['initial_state_fingerprint'] == row['initial_state_fingerprint']
    outcome, = [event for event in raw if event['event'] in {'official_outcome', 'official_nonterminal_stop'}]
    last = observations[-1]
    steps = last['step']
    assert [obs['step'] for obs in observations] == list(range(steps + 1))
    assert steps == outcome['step_count'] and 0 < steps <= row['max_steps']

    session = [event for event in server if event.get('session_id') == outcome['session_id']]
    opened, = [event for event in session if event['event'] == 'session_created']
    closed, = [event for event in session if event['event'] == 'session_closed']
    committed = [event for event in session if event['event'] == 'step_committed']
    assert [event['expected_step_index'] for event in committed] == list(range(steps))
    assert [event['next_step_index'] for event in committed] == list(range(1, steps + 1))
    assert [obs['request_id'] for obs in observations[1:]] == [ack['request_id'] for ack in committed]
    assert opened['episode_id'] == closed['episode_id'] == outcome['episode_id']
    assert all(opened[k] == expected[k] for k in ('suite', 'task_id', 'seed', 'init_state_id', 'control_mode'))
    assert opened['variant'].upper() == case and closed['next_step_index'] == steps
    first_commit = stamp(committed[0])
    action = next(event for event in reversed(raw)
                  if event['event'] == 'primitive_start' and event['time_unix'] <= first_commit)
    assert action['step'] == 0
    assert observations[0]['time_unix'] <= admissions[0]['time_unix'] <= action['time_unix']

    play = load(episode / 'result.json')
    assert play['max_episode_steps'] == row['max_steps'] and play['env_steps_total'] == steps
    assert play['status'] in {'completed', 'call_budget', 'timeout'}
    assert play['environment_success'] == outcome['success'] == committed[-1]['success'] == last['success']
    assert all(last[k] == committed[-1][k] for k in ('terminated', 'truncated'))
    if outcome['event'] == 'official_outcome':
        assert outcome['last_request_id'] == committed[-1]['request_id']
        assert outcome['status'] == closed['previous_status']
        assert bool(outcome['terminated'] or outcome['truncated'])
        assert all(outcome[k] == last[k] for k in ('terminated', 'truncated'))
        assert len(bytes.fromhex(outcome['action_chain_hash'])) == 32
        if outcome['truncated']:
            assert steps == row['max_steps']
        stop = outcome['status']
    else:
        assert not (last['success'] or last['terminated'] or last['truncated'])
        assert closed['previous_status'] == 'ready' and closed['close_reason'] == 'client_request'
        stop = {'call_budget': 'call_budget', 'timeout': 'wall_clock_budget',
                'completed': 'planner_finish'}[play['status']]
    audit = read_case(folder)
    assert audit['success'] == outcome['success']
    trigger = verify_trigger(case, observations, audit)
    goals = {}
    for i, goal in enumerate(observations[0]['goal_predicate_progress']):
        name = goal['predicate']
        progress = [obs['goal_predicate_progress'][i] for obs in observations]
        assert all(entry['predicate'] == name for entry in progress)
        goals[name] = dict(first_true=next((j for j, entry in enumerate(progress) if entry['satisfied']), None),
                           final=progress[-1]['satisfied'])
    images = [(i, item) for i, cell in enumerate(audit['cells'], 1) if cell['delivered_to_model']
              for item in cell['images'] if item is not None]
    after_trigger = next(({'cell': i, **value} for i, value in images
                          if trigger is not None and value['frame'] >= trigger), None)
    result = dict(row, success=outcome['success'], steps=steps, stop=stop, first_model_action=action['name'],
                  first_model_action_step=1, trigger_step=trigger, official_events=audit['audit_events'],
                  terminal_receipt=outcome['event'] == 'official_outcome',
                  final_request_id=committed[-1]['request_id'], official_session_id=outcome['session_id'],
                  official_episode_id=outcome['episode_id'], receipt=outcome, goal_progress=goals,
                  first_live_tool_image_after_trigger=after_trigger, calls=len(admissions),
                  estimated_paper_usd=sum(item['estimated_paper_usd'] for item in usage),
                  **{key: audit[key] for key in ('input_tokens', 'cached_input_tokens', 'output_tokens')})
    return folder, result, observations


def register(root, output, selection=None):
    matrix = load(root / 'matrix-preflight.json')
    assert matrix['passed'] and matrix['checked_rows'] == 60
    rows = matrix['selected']
    if selection:
        task, seed, case = selection
        rows = [row for row in rows
                if (str(row['base_task_id']), str(row['seed']), row['case_id']) == (task, seed, case)]
        assert len(rows) == 1
    assert rows
    server = logs(root / 'server.log')
    verified = [audit_case(root, row, server) for row in rows]
    assert len({r['official_session_id'] for _, r, _ in verified}) == len(rows)
    assert len({r['official_episode_id'] for _, r, _ in verified}) == len(rows)
    sources = freeze_check(Path(os.environ['PYRUA_FORMAL_ROOT']))
    existing = output / '正式成绩.json'
    previous = load(existing)['rows'] if existing.exists() else []
    catalog = {row['order']: row for row in previous}
    for _, row, _ in verified:
        assert catalog.setdefault(row['order'], row) == row
    assert len({row['official_episode_id'] for row in catalog.values()}) == len(catalog)
    output.mkdir(exist_ok=True, parents=True)
    for folder, row, observations in verified:
        tag = f"t{row['base_task_id']}-s{row['seed']}-{row['case_id']}"
        shutil.copyfile(folder / 'episode' / 'episode.mp4', output / f'{tag}.mp4')
        with (output / f'{tag}-逐步子目标.jsonl').open('w') as stream:
            for obs in observations:
                stream.write(json.dumps({'step': obs['step'], 'goals': obs['goal_predicate_progress']}) + '\n')
    preflight = f'矩阵预检-{root.name}.json' if previous else '矩阵预检.json'
    shutil.copyfile(root / 'matrix-preflight.json', output / preflight)
    table = dict(passed=True, planned=60, registered=len(catalog), pending=60-len(catalog),
                 frozen_sources_checked=sources, rows=[catalog[key] for key in sorted(catalog)])
    tmp = output / '正式成绩.json.tmp'
    save(tmp, table)
    tmp.replace(existing)
    for _, row, _ in verified:
        print(row['base_task_id'], row['seed'], row['case_id'], row['success'], row['steps'],
              row['trigger_step'], row['stop'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--row', nargs=3, metavar=('TASK', 'SEED', 'CASE'))
    args = parser.parse_args()
    register(args.root, args.output, args.row)
