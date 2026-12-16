"""Report registered factorial comparisons without treating an incomplete cohort as complete."""
from collections import Counter


PAIRS = {
    'tool_without_prefix': ('R', 'T'),
    'tool_with_prefix': ('P', 'TP'),
    'prefix_without_tool': ('R', 'P'),
    'prefix_with_tool': ('T', 'TP'),
}


def first_request(row):
    receipts = row.get('model_receipts') or []
    return receipts[0] if receipts else {}


def per_success(rows, field):
    successes = sum(row['success'] for row in rows)
    if not successes:
        return None
    return sum(row[field] for row in rows) / successes


def comparison(slots, control, candidate):
    pairs = [(slot, arms[control], arms[candidate])
             for slot, arms in sorted(slots.items()) if control in arms and candidate in arms]
    b = [row[1] for row in pairs]
    k = [row[2] for row in pairs]
    flips = Counter(f'{int(left["success"])}→{int(right["success"])}' for _, left, right in pairs)
    wins = [(slot, right['microdollars'] - left['microdollars']) for slot, left, right in pairs]
    cache = []
    for _, left, right in pairs:
        first_left, first_right = first_request(left), first_request(right)
        if first_left.get('cached_tokens') is not None and first_right.get('cached_tokens') is not None:
            cache.append(first_right['cached_tokens'] - first_left['cached_tokens'])
    active_b = [row['phases'] for row in b if 'phases' in row]
    active_k = [row['phases'] for row in k if 'phases' in row]
    cost_active_b = sum(row.get('active_microdollars', 0) for row in active_b)
    cost_active_k = sum(row.get('active_microdollars', 0) for row in active_k)
    calls_active_b = sum(row.get('active_requests', 0) for row in active_b)
    calls_active_k = sum(row.get('active_requests', 0) for row in active_k)
    success_b, success_k = sum(row['success'] for row in b), sum(row['success'] for row in k)
    phases_complete = len(active_b) == len(b) and len(active_k) == len(k)
    return {
        'control': control, 'candidate': candidate, 'complete_pairs': len(pairs),
        'flips': dict(flips), 'candidate_minus_control_microdollars_per_slot': wins,
        'control_successes': success_b, 'candidate_successes': success_k,
        'control_usd_per_success': (value / 1e6 if (value := per_success(b, 'microdollars')) is not None else None),
        'candidate_usd_per_success': (value / 1e6 if (value := per_success(k, 'microdollars')) is not None else None),
        'control_calls_per_success': per_success(b, 'requests'),
        'candidate_calls_per_success': per_success(k, 'requests'),
        'control_active_usd_per_success': cost_active_b / 1e6 / success_b if phases_complete and success_b else None,
        'candidate_active_usd_per_success': cost_active_k / 1e6 / success_k if phases_complete and success_k else None,
        'control_active_calls_per_success': calls_active_b / success_b if phases_complete and success_b else None,
        'candidate_active_calls_per_success': calls_active_k / success_k if phases_complete and success_k else None,
        'first_request_cache_delta_tokens_observed': sum(cache) if cache else None,
        'first_request_usage_pairs': len(cache),
    }


def analyze(slots, planned_slots, planned_arms=('R', 'T', 'P', 'TP')):
    planned_slots = set(planned_slots)
    planned_arms = set(planned_arms)
    if not set(slots) <= planned_slots:
        raise ValueError('Completion evidence contains unregistered slots')
    complete = {slot: rows for slot, rows in slots.items() if planned_arms <= rows.keys()}
    full = planned_arms == {'R', 'T', 'P', 'TP'}
    effects = {name: comparison(slots, *arms) for name, arms in PAIRS.items() if set(arms) <= planned_arms}
    interaction = {
        slot: arms['TP']['microdollars'] - arms['P']['microdollars']
        - arms['T']['microdollars'] + arms['R']['microdollars']
        for slot, arms in sorted(complete.items()) if full
    }
    screen = {}
    for candidate in sorted(planned_arms - {'R'}):
        effect = comparison(complete, 'R', candidate)
        overall_b, overall_k = (effect[k] for k in ('control_usd_per_success', 'candidate_usd_per_success'))
        active_b, active_k = (effect[k] for k in (
            'control_active_usd_per_success', 'candidate_active_usd_per_success'))
        calls_b, calls_k = (effect[k] for k in (
            'control_active_calls_per_success', 'candidate_active_calls_per_success'))
        screen[candidate] = {
            'versus_R': effect,
            'all_registered_blocks_finished': complete.keys() == planned_slots,
            'observed_success_count_not_lower': effect['candidate_successes'] >= effect['control_successes']
            if complete else None,
            'observed_success_to_failure': effect['flips'].get('1→0', 0),
            'total_cost_reduction_at_least_5_percent': overall_k <= overall_b * .95
            if overall_b and overall_k is not None else None,
            'active_cost_decreased': active_k < active_b if active_b is not None and active_k is not None else None,
            'active_calls_not_increased': calls_k <= calls_b if calls_b is not None and calls_k is not None else None,
            'prefix_attribution_review_required': candidate in {'P', 'TP'},
        }
    return {
        'complete_quartets': len(complete) if full else 0, 'planned_quartets': len(planned_slots) if full else 0,
        'all_quartets_completed': full and complete.keys() == planned_slots,
        'complete_blocks': len(complete), 'all_blocks_completed': complete.keys() == planned_slots,
        'planned_arms': sorted(planned_arms),
        'comparisons': effects, 'interaction_microdollars_by_slot': interaction,
        'candidate_screen': screen,
        'scope': 'accepted attempts; see batch summary for technical retry cost',
    }
