"""Summarize all attempts and retained paired evidence without imputing missing usage."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import random

from .ablation import analyze, comparison
from .batch import attempt_spend, prepare
from .score import classify_attempt, pair_summary


def summarize_batch(root):
    envelope = json.loads((root / 'manifest.lock.json').read_text())
    jobs = envelope['manifest']['jobs']
    request_ceiling = envelope.get('runtime', {}).get('per_request_ceiling_microdollars')
    arms = defaultdict(Counter)
    statuses = []
    accepted = defaultdict(dict)
    for job in jobs:
        for attempt in sorted((root / job['id']).glob('attempt-*')):
            row = {'job': job['id'], 'arm': job['arm'], 'slot': job['slot']['slot'],
                   'attempt': attempt.name, 'status': attempt.suffix[1:]}
            spend = attempt_spend(attempt, request_ceiling=request_ceiling)
            row.update(asdict(spend))
            statuses.append(row)
            arms[job['arm']].update(asdict(spend))
            arms[job['arm']]['attempts'] += 1
            if attempt.suffix != '.accepted':
                arms[job['arm']]['technical_attempts'] += 1
                arms[job['arm']]['technical_microdollars'] += spend.microdollars
                continue
            scope = accepted[job['slot']['slot']]
            if job['arm'] in scope:
                raise ValueError('More than one committed attempt for the same evaluation arm')
            within = attempt / 'run'
            result = classify_attempt(within, job['slot'])
            scope[job['arm']] = result
            arms[job['arm']]['success'] += int(result['success'])
            arms[job['arm']]['scored'] += 1
    summary = {}
    times = defaultdict(lambda: defaultdict(list))
    for scope in accepted.values():
        for arm, row in scope.items():
            for key, value in row.get('timing', {}).items():
                if value is not None:
                    times[arm][key].append(value)
    for arm, counts in sorted(arms.items()):
        successes = counts['success']
        summary[arm] = {**counts, 'usd_per_success': counts['microdollars'] / 1e6 / successes
                        if successes and not counts['unknown'] else None,
                        'requests_per_success': counts['requests'] / successes if successes else None}
    slots = {job['slot']['slot']: job['slot'] for job in jobs}
    paired_rows = [
        (slots[key]['suite'], slots[key]['task_id'], scope['F'], scope['K'])
        for key, scope in sorted(accepted.items()) if {'F', 'K'} <= scope.keys()
    ]
    pairs = [(row[2], row[3]) for row in paired_rows]
    stage = envelope['manifest']['stage']
    result = {'stage': stage, 'planned_episodes': len(jobs), 'attempts': statuses, 'arms': summary,
              'runtime_locked': 'runtime' in envelope,
              'timing_distributions': timing_distributions(times),
            'failed_or_interrupted_attempts': sum(row['status'] != 'accepted' for row in statuses),
            'accepted_pairs': pair_summary(pairs) if pairs else None}
    if stage == 'exit':
        result['accepted_pairs'] = summarize_exit(accepted, slots)
    if stage == 'ablation':
        result['factorial_comparisons'] = analyze(accepted, slots, {job['arm'] for job in jobs})
    if stage == 'confirm':
        result['planned_pairs'] = len(slots)
        result['all_pairs_completed'] = len(paired_rows) == len(slots)
        result['observed_discordant_slots'] = [
            {'slot': key, 'frozen_success': scope['F']['success'], 'candidate_success': scope['K']['success']}
            for key, scope in sorted(accepted.items()) if {'F', 'K'} <= scope.keys()
            and scope['F']['success'] != scope['K']['success']
        ]
        if result['all_pairs_completed']:
            result['paired_interval'] = paired_interval(paired_rows)
            registered = {(job['slot']['suite'], job['slot']['task_id'])
                          for job in prepare('ablation')['jobs']}
            attended = envelope.get('runtime', {}).get('pilot_task_keys')
            result['task_sensitivity'] = task_sensitivity(paired_rows, registered, attended)
    return result


def summarize_exit(accepted, slots):
    details = comparison(accepted, 'F', 'R')
    paired = {key: scope for key, scope in sorted(accepted.items()) if {'F', 'R'} <= scope.keys()}
    totals = pair_summary(((scope['F'], scope['R']) for scope in paired.values()), arms=('F', 'R'))
    return {
        **totals, **details, 'planned_pairs': len(slots),
        'all_pairs_completed': len(paired) == len(slots),
        'scored_arms_by_slot': {key: sorted(scope) for key, scope in sorted(accepted.items())},
        'paired_slots': [
            {'slot': key, **{
                arm: {field: scope[arm][field] for field in (
                    'success', 'terminal_kind', 'official_steps', 'requests', 'microdollars',
                    'phases', 'local_followup_denied')}
                for arm in ('F', 'R')
            }}
            for key, scope in paired.items()
        ],
    }


def timing_distributions(times):
    from math import ceil
    from statistics import median

    result = {}
    for arm, fields in sorted(times.items()):
        result[arm] = {}
        for name, values in sorted(fields.items()):
            ordered = sorted(values)
            if ordered:
                result[arm][name] = {'n': len(ordered), 'p50_s': median(ordered),
                                     'p95_s': ordered[ceil(.95 * len(ordered)) - 1]}
    return result


def effect_size(totals):
    pairs = totals['pairs']
    frozen, candidate = totals['F'], totals['K']
    return {
        'success_delta': (candidate['success'] - frozen['success']) / pairs if pairs else None,
        'cost_ratio': candidate['usd_per_success'] / frozen['usd_per_success']
        if frozen['usd_per_success'] and candidate['usd_per_success'] is not None else None,
        'call_ratio': candidate['requests_per_success'] / frozen['requests_per_success']
        if frozen['requests_per_success'] and candidate['requests_per_success'] is not None else None,
    }


def task_sensitivity(rows, registered, attended=None):
    def subset(excluded):
        kept = [(frozen, candidate) for suite, task, frozen, candidate in rows if (suite, task) not in excluded]
        totals = pair_summary(kept)
        return {**totals, **effect_size(totals)}

    groups = sorted({(suite, task) for suite, task, _, _ in rows})
    result = {
        'all_tasks': subset(set()),
        'leave_one_task_out': [
            {'suite': suite, 'task': task, **subset({(suite, task)})} for suite, task in groups
        ],
        'exclude_registered_pilot_tasks': {'tasks': sorted(registered), **subset(registered)},
    }
    if attended is not None:
        excluded = {tuple(key) for key in attended}
        result['exclude_attempted_pilot_tasks'] = {'tasks': sorted(excluded), **subset(excluded)}
    return result


def paired_interval(rows, *, draws=10000, seed=20261215):
    """Resample whole tasks within suite, preserving their paired slots."""
    clusters = defaultdict(lambda: defaultdict(list))
    for suite, task, frozen, candidate in rows:
        clusters[suite][task].append((frozen, candidate))
    if not clusters or draws < 1:
        raise ValueError('Expected paired data and a positive number of draws')
    rng = random.Random(seed)
    stock = [[tasks[key] for key in sorted(tasks)] for _, tasks in sorted(clusters.items())]
    sampled_differences = []
    cost_ratios = []
    request_ratios = []
    zeros = 0
    for _ in range(draws):
        sampled = [pair for group in stock for _ in group for pair in rng.choice(group)]
        totals = pair_summary(sampled)
        effects = effect_size(totals)
        sampled_differences.append(effects['success_delta'])
        zeros += not totals['F']['success'] or not totals['K']['success']
        if effects['cost_ratio'] is not None:
            cost_ratios.append(effects['cost_ratio'])
        if effects['call_ratio'] is not None:
            request_ratios.append(effects['call_ratio'])

    def q(values, quantile):
        ordered = sorted(values)
        return ordered[round((len(ordered) - 1) * quantile)] if ordered else None

    return {
        'task_clusters': sum(len(group) for group in stock), 'draws': draws,
        'seed': seed, 'zero_success_draws': zeros, 'undefined_cost_draws': draws - len(cost_ratios),
        'undefined_call_draws': draws - len(request_ratios),
        'success_delta_lower_95': q(sampled_differences, .05),
        'cost_ratio_upper_95': q(cost_ratios, .95), 'call_ratio_upper_95': q(request_ratios, .95),
        'success_interval_degenerate': len(set(sampled_differences)) == 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = summarize_batch(args.batch)
    with args.out.open('x') as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
    print(json.dumps({key: value for key, value in report.items() if key != 'attempts'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
