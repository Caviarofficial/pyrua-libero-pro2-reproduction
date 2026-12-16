"""Verify the frozen source inventory and official evaluation slots."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import unittest
from pathlib import Path

from .runner import STUDY


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify_sources(expected_manifest, relocations):
    manifest = json.loads(expected_manifest.read_text())
    expected = manifest['source_hashes']
    if len(expected) != 1043:
        raise ValueError('Unexpected frozen source inventory size')
    seen = set()
    results = []
    for filename, expected_hash in expected.items():
        original = Path(filename)
        options = [original]
        for old, new in relocations:
            if original.is_relative_to(old):
                options.append(new / original.relative_to(old))
        candidates = {path.resolve() for path in options if path.is_file()}
        if len(candidates) != 1:
            results.append({'source': filename, 'status': 'ambiguous' if candidates else 'missing'})
            continue
        path = candidates.pop()
        if path in seen:
            results.append({'source': filename, 'status': 'duplicate_destination'})
            continue
        seen.add(path)
        actual = sha256(path)
        results.append({'source': filename, 'mapped': str(path), 'before': expected_hash,
                        'after': actual, 'status': 'ok' if actual == expected_hash else 'changed'})
    return results


def verify_slots(study):
    with (study / 'slots.csv').open() as source:
        rows = list(csv.DictReader(source))
    counts = Counter(row['stage'] for row in rows)
    if len({row['slot'] for row in rows}) != 132 or counts != {
        'long60': 60, 'held36': 36, 'recovery12': 12, 'extra24': 24,
    }:
        raise ValueError('Invalid registered slot inventory')
    budgets = {'libero_10': '520', 'libero_goal': '300', 'libero_object': '280', 'libero_spatial': '220'}
    for row in rows:
        fingerprint = bytes.fromhex(row['initial'])
        plan = bytes.fromhex(row['plan'])
        if (row['max_steps'] != budgets[row['suite']] or row['limit'] != '40'
                or (row['seed'], row['init_state_id']) not in {('142', '0'), ('143', '1')}
                or len(fingerprint) != 32 or len(plan) != 32):
            raise ValueError(f"Invalid slot {row['slot']}")
    return counts


def verify_faults():
    class Report(unittest.TestResult):
        def __init__(self):
            super().__init__()
            self.passed = []

        def addSuccess(self, test):
            super().addSuccess(test)
            self.passed.append(test.id())

    root = Path(__file__).resolve().parents[3]
    tests = unittest.defaultTestLoader.discover(str(Path(__file__).parent), top_level_dir=str(root))
    report = Report()
    tests.run(report)
    return {'passed': report.passed, 'skipped': [(test.id(), reason) for test, reason in report.skipped],
            'failures': [test.id() for test, _ in report.failures],
            'errors': [test.id() for test, _ in report.errors]}


def finish_pair_events(study):
    """Read the finish fixture, projecting only the fields needed for verification."""
    bundle = study / 'finish-pair-events.json'
    if bundle.is_file():
        return json.loads(bundle.read_text())
    fixture = study / 'pro2-finish-pair-01/play'
    runs = {}
    for name in ('native', 'automatic'):
        run = fixture / name
        episode = run / 'episode'
        details = [json.loads(line) for line in (episode / 'pro2-events.jsonl').read_text().splitlines()]
        reset, = (row for row in details if row['event'] == 'observation' and row['step'] == 0)
        outcome, = (row for row in details if row['event'] == 'official_outcome')
        wire = [json.loads(line) for line in (run / 'requests.jsonl').read_text().splitlines()]
        tools = json.loads((episode / 'tool_turns.json').read_text())
        result = json.loads((episode / 'result.json').read_text())
        runs[name] = {
            'initial': reset['reproducibility']['initial_state_fingerprint'],
            'official': {key: outcome[key] for key in (
                'status', 'success', 'terminated', 'truncated', 'reward', 'step_count', 'action_chain_hash')},
            'tools': [{key: row[key] for key in ('tool', 'ok', 'moved', 'env_steps')} for row in tools],
            'result': {key: result[key] for key in ('status', 'environment_success', 'codex_returncode')},
            'wire': [{key: row[key] for key in (
                'event', 'index', 'mock_provider', 'terminal_enabled', 'transform',
                'complete', 'count', 'returncode', 'close_origin') if key in row} for row in wire],
        }
    return runs


def verify_finish_pair(runs):
    native, automatic = runs['native'], runs['automatic']
    outcome = native['official']
    if (native['initial'] != automatic['initial'] or outcome != automatic['official']
            or len(bytes.fromhex(native['initial'])) != 32
            or len(bytes.fromhex(outcome['action_chain_hash'])) != 32
            or (outcome['status'], outcome['truncated'], outcome['terminated'],
                outcome['success'], outcome['step_count']) != ('truncated', True, False, False, 1)):
        raise ValueError('Finish fixture differs at reset or official terminal state')
    counts = {}
    for name, expected_count, tool_names, code in (
            ('native', 3, ['python', 'finish'], 0), ('automatic', 1, ['python'], -15)):
        run = runs[name]
        if run['tools'] != [
            {'tool': tool, 'ok': True, 'moved': tool == 'python', 'env_steps': int(tool == 'python')}
            for tool in tool_names
        ] or run['result'] != {'status': 'completed', 'environment_success': False, 'codex_returncode': code}:
            raise ValueError(f'Unexpected tool trace or CLI exit in {name} finish fixture')
        wire = run['wire']
        launches = [row for row in wire if row['event'] == 'candidate_planner_launch']
        if launches != [{'event': 'candidate_planner_launch', 'mock_provider': True,
                         'terminal_enabled': name == 'automatic'}]:
            raise ValueError(f'Unexpected provider or guard mode in {name} finish fixture')
        admitted = [row for row in wire if row['event'] == 'request_admitted']
        if len(admitted) != expected_count or any(row['transform'] != 'disabled' for row in admitted):
            raise ValueError(f'Unexpected request admission in {name} finish fixture')
        for event, rows in [('response_completed', wire),
                            ('stream_closed', [row for row in wire if row.get('complete') is True])]:
            if [row['index'] for row in rows if row['event'] == event] != [row['index'] for row in admitted]:
                raise ValueError(f'Incomplete transport trace in {name} finish fixture')
        closure = [row['event'] for row in wire if row['event'] in {
            'terminal_latched', 'tool_flushed', 'post_terminal_request', 'planner_stopped', 'runtime_closed'}]
        expected_closure = ['terminal_latched', 'tool_flushed', 'post_terminal_request',
                            'planner_stopped', 'runtime_closed'] if name == 'automatic' else []
        if closure != expected_closure:
            raise ValueError(f'Unexpected terminal event order in {name} finish fixture')
        counts[name] = len(admitted)
    return {'same_initial_and_action_chain': True, 'official_result': 'truncated',
            'loopback_model_requests': counts, 'requests_avoided': counts['native'] - counts['automatic']}


def verify_http(study):
    base = study / 'pro2-cli-chain-04/chain'
    records = []
    for kind, status, requests in [('success', 'ARCHIVED', 1), ('truncated', 'ARCHIVED', 1),
                                   ('running', 'RUNNING', 2)]:
        episode = base / kind
        entry = json.loads((episode / 'result.json').read_text())
        events = entry['events']
        receipts = [row for row in events if row['event'] == 'response_completed']
        if (entry['case'] != kind or entry['phase'] != status or entry['upstream'] != requests
                or len(receipts) != requests):
            raise ValueError(f'Invalid frozen CLI fixture for {kind}')
        if kind != 'running':
            official = json.loads((episode / 'official.json').read_text())
            if (official['success'] != (kind == 'success') or official['truncated'] != (kind == 'truncated')
                    or official['step_count'] != entry['reported']['step']):
                raise ValueError('Official outcome mismatch in HTTP fixture')
            names = [e['event'] for e in events]
            if not names.index('tool_flushed') < names.index('planner_stopped') < names.index('runtime_closed'):
                raise ValueError('HTTP fixture closed before delivery')
        records.append({'case': kind, 'phase': status, 'loopback_model_requests': requests})
    return {'fixtures': records, 'finish_pair': verify_finish_pair(finish_pair_events(study)),
            'real_model_requests': 0,
            'scope': 'validate saved official Pro2.0 plus frozen CLI fixture evidence'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['inventory', 'fault-injection', 'local-http'], required=True)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--no-model', action='store_true')
    parser.add_argument('--acceptance-report', type=Path)
    parser.add_argument('--map', nargs=2, metavar=('OLD', 'NEW'), action='append', default=[])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not (args.offline or args.no_model):
        parser.error('Verification requires --offline or --no-model')
    if args.stage == 'inventory':
        if not args.acceptance_report:
            parser.error('Inventory requires the frozen acceptance report')
        relocations = [(Path(old), Path(new)) for old, new in args.map]
        sources = verify_sources(args.acceptance_report, relocations)
        results = {'sources': dict(Counter(row['status'] for row in sources)),
                   'slots': dict(verify_slots(STUDY))}
        full = {**results, 'files': sources}
        ok = results['sources'] == {'ok': 1043}
    elif args.stage == 'fault-injection':
        full = verify_faults()
        results = {'passed': len(full['passed']), 'skipped': len(full['skipped']),
                   'failures': len(full['failures']), 'errors': len(full['errors'])}
        ok = not (results['failures'] or results['errors'])
    else:
        full = results = verify_http(STUDY)
        ok = True
    if args.output:
        with args.output.open('x') as output:
            json.dump(full, output, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
