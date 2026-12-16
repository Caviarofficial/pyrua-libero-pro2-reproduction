"""Materialize immutable schedules and track all attempted runs with crash recovery."""
import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
from pathlib import Path
import re

from .accounting import reconcile
from .replay import read
from .runner import STUDY

STAGES = ('exit', 'ablation', 'vision', 'confirm')
FLAVORS = {'exit': {'F', 'R'}, 'ablation': {'R', 'T', 'P', 'TP'},
           'vision': {'K', 'KV'}, 'confirm': {'F', 'K'}}
SECOND32_CONTEMPORARY_BLOCKS = frozenset({33, 34, 35, 36, 43, 44, 45, 51})
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def prepare(stage, study=STUDY, *, arms=None, confirm_milestone=None):
    if arms is not None and (stage != 'ablation' or set(arms) not in ({'R', 'T'}, {'R', 'P'})
                             or len(arms) != 2):
        raise ValueError('Reduced ablation requires R/T or R/P')
    active = set(arms) if arms is not None else FLAVORS[stage]
    sources = ('slots.csv', 'confirm.csv' if stage == 'confirm' else 'pilot.csv')
    slots = {row['slot']: row for row in table(study / sources[0])}
    rows = table(study / sources[1])
    if confirm_milestone is not None:
        if stage != 'confirm' or confirm_milestone not in {
                'first32', 'first32-tp-remainder', 'second32-tp-with-controls', 'stage3-tp-last68'}:
            raise ValueError('Unknown confirmation milestone')
        order_source = '扩大确认排程-提案.csv'
        order = table(study / order_source)
        by_slot = {row['slot']: row for row in rows}
        if (len(order) != 132 or set(by_slot) != {row['slot'] for row in order}
                or any(row['new_block'] != str(i)
                       or row['milestone'] != ('first32' if i <= 32 else 'remaining100')
                       or row['confirm_block'] != by_slot[row['slot']]['block']
                       or row['sequence'] != by_slot[row['slot']]['sequence']
                       for i, row in enumerate(order, 1))):
            raise ValueError('The confirmation order must preserve every registered slot and arm order')
        windows = {'second32-tp-with-controls': slice(32, 64), 'stage3-tp-last68': slice(64, None)}
        selected = order[windows.get(confirm_milestone, slice(0, 32))]
        if confirm_milestone == 'stage3-tp-last68':
            active = {'K'}
        rows = [{**row, 'block': row['new_block']} for row in selected]
        if confirm_milestone == 'first32-tp-remainder':
            # The first seven candidate episodes are already committed in the paired batch.
            rows = rows[7:]
            active = {'K'}
        sources += (order_source,)
    if stage == 'exit':
        rows = [{**row, 'sequence': sequence}
                for row, sequence in zip(rows[:2], ('F,R', 'R,F'), strict=True)]
    if stage == 'vision':
        rows = [{**row, 'sequence': 'K,KV' if int(row['block']) % 2 else 'KV,K'}
                for row in rows]
    jobs = []
    for row in rows:
        sequence = row['sequence'].split(',')
        if set(sequence) != FLAVORS[stage] or len(set(sequence)) != len(sequence):
            raise ValueError('Unexpected experimental arm sequence')
        for arm in sequence:
            if arm not in active:
                continue
            if (confirm_milestone == 'second32-tp-with-controls' and arm == 'F'
                    and int(row['block']) not in SECOND32_CONTEMPORARY_BLOCKS):
                continue
            index = len(jobs) + 1
            if confirm_milestone in {'first32-tp-remainder', 'second32-tp-with-controls', 'stage3-tp-last68'}:
                index = 2 * int(row['block']) - 1 + sequence.index(arm)
            jobs.append({'id': f'{index:04d}-{arm}', 'block': int(row['block']),
                         'arm': arm, 'slot': slots[row['slot']]})
    expected = {'exit': 4, 'ablation': 8 * len(active), 'vision': 16,
                'confirm': 64 if confirm_milestone else 264}
    if confirm_milestone == 'first32-tp-remainder':
        expected['confirm'] = 25
    if confirm_milestone == 'second32-tp-with-controls':
        expected['confirm'] = 40
    if confirm_milestone == 'stage3-tp-last68':
        expected['confirm'] = 68
    if len(jobs) != expected[stage] or len({(j['slot']['slot'], j['arm']) for j in jobs}) != len(jobs):
        raise ValueError('Schedule contains omissions or duplicates')
    manifest = {'stage': stage, 'sources': {name: digest(study / name) for name in sources},
                'jobs': jobs, 'planned_episodes': len(jobs),
                'planned_request_ceiling': sum(int(j['slot']['limit']) for j in jobs)}
    if arms is not None:
        manifest['arms'] = sorted(active)
    if confirm_milestone is not None:
        manifest['confirm_milestone'] = confirm_milestone
    return manifest


@dataclass(frozen=True)
class Spend:
    requests: int = 0
    microdollars: int = 0
    unknown: int = 0
    above_request_ceiling: int = 0


def attempt_ledger(path):
    ledger = path / 'requests.jsonl'
    nested = path / 'run/requests.jsonl'
    if ledger.exists() and nested.exists():
        raise ValueError('Ambiguous attempt request ledger')
    if nested.exists():
        ledger = nested
    if not ledger.exists():
        return []
    return list(read(ledger))


def attempt_spend(path, *, request_ceiling=None):
    admitted, usage = reconcile(attempt_ledger(path))
    known = [item.microdollars for item in usage.values() if item is not None]
    return Spend(len(admitted), sum(known), len(admitted) - len(known),
                 sum(amount > request_ceiling for amount in known) if request_ceiling is not None else 0)


class BatchJournal:
    """Keep incomplete and technical attempts on disk. Only committed pairs can score."""
    def __init__(self, root, manifest, *, max_attempts, request_limit, microdollar_limit, runtime_evidence=None,
                 approved_unknown_attempts=()):
        self.root = Path(root)
        self.jobs = {row['id']: row for row in manifest['jobs']}
        self.manifest = manifest
        self.runtime_evidence = runtime_evidence
        self.approved_unknown_attempts = frozenset(approved_unknown_attempts)
        self.request_ceiling = (runtime_evidence or {}).get('per_request_ceiling_microdollars')
        self.limits = {'max_attempts': max_attempts, 'request_limit': request_limit,
                       'microdollar_limit': microdollar_limit}
        if any(value < 1 for value in self.limits.values() if value is not None):
            raise ValueError('All limits must be positive')

    @contextmanager
    def locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / '.owner').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            saved = self.root / 'manifest.lock.json'
            envelope = {'manifest': self.manifest, 'limits': self.limits}
            if self.runtime_evidence is not None:
                envelope['runtime'] = self.runtime_evidence
            if not saved.exists():
                self._write(saved, envelope)
            elif json.loads(saved.read_text()) != envelope:
                raise ValueError('Attempt to resume using a changed manifest or budget or runtime')
            if self.runtime_evidence is not None:
                environment = self.root / 'environment.json'
                if not environment.exists():
                    self._write(environment, self.runtime_evidence)
                elif json.loads(environment.read_text()) != self.runtime_evidence:
                    raise ValueError('Saved runtime evidence disagrees with the locked manifest')
            yield self

    @staticmethod
    def _write(path, payload):
        temp = path.with_suffix('.new')
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
        temp.replace(path)

    def attempts(self):
        return sorted(self.root.glob('*/attempt-*'))

    def totals(self):
        values = [attempt_spend(path, request_ceiling=self.request_ceiling) for path in self.attempts()]
        return Spend(*(sum(getattr(item, field) for item in values)
                       for field in ('requests', 'microdollars', 'unknown', 'above_request_ceiling')))

    def next_job(self):
        for identifier in self.jobs:
            if not list((self.root / identifier).glob('attempt-*.accepted')):
                return identifier
        return None

    def begin(self, identifier, *, reserve_requests, reserve_microdollars):
        if not SAFE_ID.fullmatch(identifier) or identifier != self.next_job():
            raise ValueError('Expected the next registered arm in order')
        prior = self.attempts()
        if any(path.suffix == '.running' for path in prior):
            raise ValueError('Resolve interrupted attempts before continuing')
        if len(prior) >= self.limits['max_attempts']:
            raise ValueError('Attempt ceiling reached')
        spend = self.totals()
        if spend.unknown:
            unresolved = [path for path in prior if attempt_spend(path).unknown]
            if self.limits['microdollar_limit'] is not None or any(
                    path.suffix != '.technical'
                    or path.relative_to(self.root).as_posix() not in self.approved_unknown_attempts
                    for path in unresolved):
                raise ValueError('Unknown provider charge remains unresolved')
        if spend.above_request_ceiling:
            raise ValueError('An earlier request exceeded the locked per-request cost ceiling')
        limit = self.limits['microdollar_limit']
        if reserve_requests <= 0 or (limit is not None and (
                reserve_microdollars is None or reserve_microdollars <= 0)):
            raise ValueError('Expected request reservation and any configured cost reservation')
        if spend.requests + reserve_requests > self.limits['request_limit']:
            raise ValueError('Insufficient request budget')
        if limit is not None and spend.microdollars + reserve_microdollars > limit:
            raise ValueError('Insufficient cost budget')
        parent = self.root / identifier
        count = len(list(parent.glob('attempt-*'))) + 1
        path = parent / f'attempt-{count:03d}.running'
        path.mkdir(parents=True, exist_ok=False)
        self._write(path / 'attempt.json', {'job': self.jobs[identifier],
                                           'reserved_requests': reserve_requests,
                                           'reserved_microdollars': reserve_microdollars})
        return path

    def run_attempt(self, identifier, launch, *, reserve_requests, reserve_microdollars):
        from .score import classify_attempt

        path = self.begin(identifier, reserve_requests=reserve_requests,
                          reserve_microdollars=reserve_microdollars)
        try:
            status = launch(self.jobs[identifier], path / 'run')
            if status:
                self.finalize(path, accepted=False, note=f'launcher_exit_{status}')
                return None
            result = classify_attempt(path / 'run', self.jobs[identifier]['slot'])
            self.finalize(path, accepted=True)
            return result
        except (OSError, ValueError, RuntimeError) as exc:
            if path.is_dir():
                self.finalize(path, accepted=False, note=type(exc).__name__)
            raise

    def finalize(self, path, *, accepted, note=None):
        if path.parent.parent != self.root or path.suffix != '.running':
            raise ValueError('Expected an owned running attempt')
        spend = attempt_spend(path, request_ceiling=self.request_ceiling)
        meta = json.loads((path / 'attempt.json').read_text())
        reserved_cost = meta['reserved_microdollars']
        if (accepted and (spend.requests < 1 or spend.unknown or spend.above_request_ceiling
                          or spend.requests > meta['reserved_requests']
                          or (reserved_cost is not None and spend.microdollars > reserved_cost))):
            raise ValueError('Cannot accept an incomplete or over-budget ledger')
        self._write(path / 'disposition.json', {'accepted': accepted, 'note': note,
                                                'spend': asdict(spend)})
        path.rename(path.with_suffix('.accepted' if accepted else '.technical'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=STAGES)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arms', nargs=2, choices=['R', 'T', 'P'])
    parser.add_argument('--confirm-milestone', choices=[
        'first32', 'first32-tp-remainder', 'second32-tp-with-controls', 'stage3-tp-last68'])
    args = parser.parse_args()
    result = prepare(args.stage, arms=args.arms, confirm_milestone=args.confirm_milestone)
    with args.out.open('x') as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps({key: value for key, value in result.items() if key != 'jobs'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
