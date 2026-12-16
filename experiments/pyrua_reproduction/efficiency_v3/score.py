"""Reconcile official outcomes and real request receipts for paired efficiency runs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .accounting import reconcile
from .replay import read


def request_metrics(requests):
    before = {r['index']: r for r in requests if r['event'] == 'request_admitted'}
    after = {r['index']: r for r in requests if r['event'] == 'response_completed'}
    rows = []
    for index, admission in sorted(before.items()):
        receipt = after.get(index) or {}
        usage = receipt.get('usage') or {}
        counts = usage.get('input_tokens_details') or {}
        fields = (usage.get('attribution') or {}).get('request_fields') or {}
        rows.append({
            'index': index, 'first': index == 1, 'input_tokens': usage.get('input_tokens'),
            'cached_tokens': counts.get('cached_tokens'), 'output_tokens': usage.get('output_tokens'),
            'tools_input_tokens': (fields.get('tools') or {}).get('input_tokens'),
            'tools_cached_tokens': (fields.get('tools') or {}).get('cached_tokens'),
            'model_requested': admission.get('model'), 'model_returned': receipt.get('model'),
            'tools_sha256': admission.get('tools_sha256'),
            'developer_prefix_digests': admission.get('developer_prefix_digests'),
            'guide_positions': admission.get('guide_positions'),
            'wire_sha256': admission.get('wire_sha256'),
        })
    return rows


def time_intervals(observations, outcome, result):
    """Use environment events for intervals and durations supplied by native play."""
    start = observations[0]['time_unix']
    first = observations[1]['time_unix'] if len(observations) > 1 else None
    terminal = next((row['time_unix'] for row in observations
                     if row.get('terminated') or row.get('truncated')), None)

    def nonnegative(a, b):
        delta = None if a is None or b is None else a - b
        return delta if delta is not None and delta >= 0 else None

    return {
        'reset_to_first_action_receipt_s': nonnegative(first, start),
        'reset_to_official_terminal_s': nonnegative(terminal, start),
        'terminal_to_official_outcome_fetch_s': nonnegative(outcome.get('time_unix'), terminal),
        'policy_wall_s': result.get('policy_wall_s'),
        'total_wall_s': result.get('total_wall_s'),
    }


def classify_attempt(attempt, slot):
    episode = attempt / 'episode'
    events = list(read(episode / 'pro2-events.jsonl'))
    config, = (row for row in events if row['event'] == 'episode_configuration')
    pairs = {'suite': 'suite', 'task_id': 'task_id', 'seed': 'seed', 'init_state_id': 'init_state_id',
             'variant': 'variant', 'max_steps': 'max_steps'}
    if any(str(config[key]) != str(slot[value]) for key, value in pairs.items()):
        raise ValueError('Official configuration differs from the registered slot')
    if config['prefix_steps'] or not config['native_policy_inputs']:
        raise ValueError('Unexpected prefix or nonnative policy images')
    obs = [row for row in events if row['event'] == 'observation']
    outcome, = (row for row in events if row['event'] in {'official_outcome', 'official_nonterminal_stop'})
    if [row['step'] for row in obs] != list(range(outcome['step_count'] + 1)):
        raise ValueError('Incomplete official observation chain')
    initial = obs[0]['reproducibility']
    if (initial['initial_state_fingerprint'] != slot['initial']
            or initial['perturbation_plan_fingerprint'] != slot['plan']):
        raise ValueError('Official reset or perturbation plan differs from the registered slot')
    if outcome['event'] == 'official_outcome':
        if outcome['last_request_id'] != obs[-1]['request_id']:
            raise ValueError('Official outcome points at a different step')
        if bool(outcome['success']) != bool(obs[-1]['success']):
            raise ValueError('Official success disagrees with the last observation')
    if outcome['success'] and not outcome.get('terminated'):
        raise ValueError('Missing successful official termination')
    result = json.loads((episode / 'result.json').read_text())
    if result['status'] not in {'completed', 'call_budget'}:
        raise ValueError('Planned attempt does not have a scoreable result')
    if result['environment_success'] != outcome['success']:
        raise ValueError('Frozen play and official judge disagree')
    close = episode / 'v3-close.json'
    if close.exists():
        receipt = json.loads(close.read_text())['official']
        if receipt != outcome:
            raise ValueError('Candidate closure differs from the authoritative outcome')
    transport = attempt / 'transport-report.json'
    if transport.is_file():
        evidence = json.loads(transport.read_text())
        if not evidence.get('transport_passed') or evidence.get('outer_watchdog_fired'):
            raise ValueError('Baseline supervisor reported a transport failure')
    requests = list(read(attempt / 'requests.jsonl'))
    if any(event.get('mock_provider') for event in requests):
        raise ValueError('Mock upstream usage is excluded from formal scoring')
    admits, usage = reconcile(requests)
    if not 0 < len(admits) <= int(slot['limit']) or any(usage.get(i) is None for i in admits):
        raise ValueError('Confirmed attempt has missing usage or invalid budget')
    first_terminal = next((x['time_unix'] for x in obs if x.get('terminated') or x.get('truncated')), None)
    totals = Counter()
    phase_by_request = {}
    for index, request in admits.items():
        if first_terminal is None or request['time_unix'] <= first_terminal:
            phase = 'active'
        else:
            phase = 'success_tail' if outcome['success'] else 'truncated_tail'
        phase_by_request[index] = phase
        totals[f'{phase}_requests'] += 1
        totals[f'{phase}_microdollars'] += usage[index].microdollars
    return {'success': bool(outcome['success']), 'requests': len(admits),
            'microdollars': sum(value.microdollars for value in usage.values()), 'phases': dict(totals),
            'terminal_kind': outcome.get('status', 'nonterminal_stop'),
            'official_steps': outcome['step_count'],
            'local_followup_denied': sum(event['event'] == 'post_terminal_request' for event in requests),
            'model_receipts': [{**row, 'phase': phase_by_request[row['index']]}
                               for row in request_metrics(requests)],
            'timing': time_intervals(obs, outcome, result)}


def pair_summary(pairs, *, arms=('F', 'K')):
    totals = {arm: Counter() for arm in arms}
    flips = Counter()
    for frozen, candidate in pairs:
        flips[f'{int(frozen["success"])}→{int(candidate["success"])}'] += 1
        for arm, row in zip(arms, (frozen, candidate), strict=True):
            totals[arm].update({k: row[k] for k in ('success', 'requests', 'microdollars')})
    result = {'pairs': sum(flips.values()), 'flips': dict(flips)}
    for arm, values in totals.items():
        successes = values['success']
        result[arm] = {**values, 'usd_per_success': values['microdollars'] / 1e6 / successes if successes else None,
                       'requests_per_success': values['requests'] / successes if successes else None}
    return result


def offline_score(study):
    def stage(entry, path):
        if entry['suite'] == 'libero_10':
            return 'long60'
        if 'pyrua-heldout36-' in str(path):
            return 'held36'
        if 'pyrua-phase3-' in str(path):
            return 'recovery12'
        return 'extra24'

    with (study / 'slots.csv').open() as source:
        inventory = {
            (row['stage'], row['suite'], row['task_id'], row['seed'], row['variant']): row
            for row in csv.DictReader(source)
        }
    counts = Counter()
    phases = Counter()
    seen = set()
    for entry in list(read(study.parent / 'improvement/132动作证据时间线.jsonl'))[1:]:
        path = Path(entry['episode']).parent
        slot = inventory[stage(entry, path), entry['suite'], entry['task'], entry['seed'], entry['variant']]
        if slot['slot'] in seen:
            raise ValueError('Duplicate historical slot')
        seen.add(slot['slot'])
        score = classify_attempt(path, slot)
        counts.update({field: score[field] for field in ('success', 'requests', 'microdollars')})
        phases.update(score['phases'])
    if seen != {slot['slot'] for slot in inventory.values()}:
        raise ValueError('Incomplete historical score inventory')
    return {'episodes': len(seen), **counts, 'phases': dict(phases), 'scope': 'historical original only'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=['offline', 'paired'], default='paired')
    parser.add_argument('--slots', type=Path)
    parser.add_argument('--manifest', type=Path,
                        help='CSV with slot,frozen,candidate and one accepted attempt path per arm')
    args = parser.parse_args()
    if args.scope == 'offline':
        from .runner import STUDY
        print(json.dumps(offline_score(STUDY), ensure_ascii=False, indent=2))
        return
    if not args.slots or not args.manifest:
        parser.error('Paired score requires --slots and --manifest')
    with args.slots.open() as source:
        slots = {row['slot']: row for row in csv.DictReader(source)}
    with args.manifest.open() as source:
        rows = list(csv.DictReader(source))
    if not rows or len({row['slot'] for row in rows}) != len(rows):
        raise ValueError('Expected nonempty unique paired slots')
    reports = [(classify_attempt(Path(row['frozen']), slots[row['slot']]),
                classify_attempt(Path(row['candidate']), slots[row['slot']])) for row in rows]
    print(json.dumps(pair_summary(reports), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
