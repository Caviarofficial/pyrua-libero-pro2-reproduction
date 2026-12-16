"""Stop a batch on observed regressions and keep immutable paired evidence."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .replay import read


CONTROLS = {'exit': ('F', ('R',)), 'ablation': ('R', ('T', 'P', 'TP')),
            'vision': ('K', ('KV',)), 'confirm': ('F', ('K',))}


def pairing_findings(stage, scored):
    control, variants = CONTROLS[stage]
    groups = defaultdict(dict)
    for row in scored:
        block, arm = row['block'], row['arm']
        if arm in groups[block]:
            raise ValueError('Duplicate committed arm in an evaluation block')
        groups[block][arm] = row
    findings = []
    for block, arms in sorted(groups.items()):
        base = arms.get(control)
        if base is None or not base['success']:
            continue
        for name in variants:
            changed = arms.get(name)
            if changed is not None and not changed['success']:
                if changed['slot'] != base['slot']:
                    raise ValueError('Registered variants in a block have different slots')
                findings.append({'block': block, 'slot': base['slot'], 'control': base,
                                 'candidate': changed, 'classification': 'success_to_failure_unreviewed'})
    return findings


def capture_attempt(attempt):
    episode = attempt / 'run/episode'
    outcome, = (event for event in read(episode / 'pro2-events.jsonl')
                if event['event'] in {'official_outcome', 'official_nonterminal_stop'})
    artifacts = {}
    for name in ('pro2-events.jsonl', 'tool_turns.json', 'calls.jsonl', 'episode.mp4'):
        artifact = episode / name
        if artifact.is_file():
            artifacts[name] = str(artifact.resolve())
    return {'success': bool(outcome['success']), 'terminal_kind': outcome.get('status', 'nonterminal_stop'),
            'official_steps': outcome['step_count'], 'action_chain': outcome.get('action_chain_hash'),
            'artifacts': artifacts}


def first_difference(control, candidate):
    def evidence(row):
        return list(read(Path(row['artifacts']['pro2-events.jsonl'])))

    left, right = evidence(control), evidence(candidate)
    starts = lambda rows: [row for row in rows if row['event'] == 'primitive_start']
    views = lambda rows: [row for row in rows if row['event'] == 'observation']
    a, b = starts(left), starts(right)
    x, y = views(left), views(right)
    difference = {}
    for index, (frozen, changed) in enumerate(zip(a, b), start=1):
        if any(frozen.get(key) != changed.get(key) for key in ('name', 'step', 'arguments')):
            difference['first_different_primitive'] = {
                'position': index,
                'control': {k: frozen.get(k) for k in ('name', 'step')},
                'candidate': {k: changed.get(k) for k in ('name', 'step')},
                'arguments_differ': frozen.get('arguments') != changed.get('arguments'),
            }
            break
    difference['primitive_counts'] = [len(a), len(b)]
    for frozen, changed in zip(x, y):
        if frozen['step'] != changed['step']:
            break
        fields = [key for key in ('images', 'eef_pos', 'goal_predicate_progress', 'audit')
                  if frozen.get(key) != changed.get(key)]
        if fields:
            difference['first_different_official_observation'] = {'step': frozen['step'], 'fields': fields}
            break
    return difference


def review_batch(journal, authorized_digests=(), *, block=None):
    scored = []
    for identifier, job in journal.jobs.items():
        if block is not None and job['block'] != block:
            continue
        accepted = sorted((journal.root / identifier).glob('attempt-*.accepted'))
        if len(accepted) > 1:
            raise ValueError('Ambiguous committed attempt')
        if not accepted:
            continue
        attempt, = accepted
        scored.append({'block': job['block'], 'arm': job['arm'], 'slot': job['slot']['slot'],
                       **capture_attempt(attempt)})
    findings = pairing_findings(journal.manifest['stage'], scored)
    unresolved = []
    for item in findings:
        item['first_differences'] = first_difference(item['control'], item['candidate'])
        payload = json.dumps(item, sort_keys=True, ensure_ascii=False).encode()
        digest = hashlib.sha256(payload).hexdigest()
        record = {**item, 'review_digest': digest}
        path = journal.root / f'review-{item["block"]:03d}-{item["candidate"]["arm"]}.json'
        if path.exists():
            if json.loads(path.read_text()) != record:
                raise ValueError('Prior review no longer matches accepted attempt evidence')
        else:
            journal._write(path, record)
        if digest not in authorized_digests:
            unresolved.append(path)
    return unresolved
