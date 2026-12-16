"""Resolve an exact v3 slot and start an isolated candidate episode."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

from .budget import authorized_cost
from .play_adapter import PlayAdapter


STUDY = Path(__file__).resolve().parents[3] / 'reports/pyrua-pro2-plan/efficiency-v3'
UNSUPPORTED = ('CANDIDATE_ARM', 'CANDIDATE_MONITOR', 'PREFIX_PROOF', 'MATCHED_VLA_SEED')


def get_slot(identifier):
    with (STUDY / 'slots.csv').open() as source:
        matches = [row for row in csv.DictReader(source) if row['slot'] == identifier]
    if len(matches) != 1:
        raise ValueError('Expected one exact slot identifier')
    return matches[0]


def episode_args(row, out, home, codex, vla, sam):
    return [
        '--robot', 'libero', '--arm', 'cells', '--runtime', 'codex',
        '--suite', row['suite'], '--task', row['task_id'], '--seed', row['seed'],
        '--model', 'gpt-6-astra', '--reasoning', 'high', '--cuda-device', '0',
        '--primitives', 'full', '--guides', '--images', 'on-demand', '--feedback', 'pure',
        '--max-turns', '100000', '--max-episode-steps', row['max_steps'], '--budget-s', '7200', '--codex-bin', str(codex),
        '--codex-home', str(home), '--vla-endpoint', vla, '--sam3-endpoint', sam,
        '--out', str(out),
    ]


def episode_settings(row):
    return {
        'PYRUA_PRO2_VARIANT': row['variant'],
        'PYRUA_PRO2_INIT_STATE_ID': row['init_state_id'],
        'PYRUA_PRO2_MAX_STEPS': row['max_steps'],
        'PYRUA_PRO2_EXPECTED_INITIAL_STATE': row['initial'],
        'PYRUA_PRO2_EXPECTED_PLAN': row['plan'],
        'PYRUA_PRO2_NATIVE_POLICY': '1',
        'PYRUA_PRO2_GOAL_AUDIT': '1',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slot', required=True)
    parser.add_argument('--arm', required=True, choices=['R', 'T', 'P', 'TP'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--codex', type=Path)
    parser.add_argument('--codex-home', type=Path)
    parser.add_argument('--vla')
    parser.add_argument('--sam')
    parser.add_argument('--mock-upstream')
    parser.add_argument('--prefix-proof', type=Path)
    parser.add_argument('--sam-checkpoint', type=Path)
    parser.add_argument('--vision-proof', type=Path)
    parser.add_argument('--authorized-run', type=Path,
                        help='Frozen authorization manifest naming this exact slot and arm')
    parser.add_argument('--execute-local-fixture', action='store_true')
    args = parser.parse_args()
    row = get_slot(args.slot)
    environment = episode_settings(row)
    out = args.output.resolve()
    if not (args.execute_local_fixture or args.authorized_run):
        print(json.dumps({'slot': row, 'arm': args.arm, 'environment': environment,
                          'output': str(out), 'mode': 'plan-only'}, indent=2))
        return 0
    if args.execute_local_fixture and args.authorized_run:
        parser.error('Select either local fixture or authorized evaluation')
    if not all((args.codex, args.codex_home, args.vla, args.sam)):
        parser.error('Execution requires CLI, isolated configuration and tool services')
    if any(os.environ.get(f'PYRUA_PRO2_{setting}') for setting in UNSUPPORTED):
        parser.error('Existing policy intervention or prefix override is active')

    def local(endpoint):
        parsed = urlsplit(endpoint)
        return parsed.scheme == 'http' and parsed.hostname == '127.0.0.1' and parsed.port

    if not all(local(endpoint) for endpoint in (args.vla, args.sam, os.environ.get('PYRUA_PRO2_URL', ''))):
        parser.error('The official bridge and local model services must use loopback')
    cost = None
    if args.execute_local_fixture:
        if not args.mock_upstream or not local(args.mock_upstream):
            parser.error('Use an isolated loopback mock upstream')
        upstream = args.mock_upstream
    else:
        grant = json.loads(args.authorized_run.read_text())
        approved = (grant.get('slot') == row['slot'] and grant.get('arm') == args.arm
                    and grant.get('output') == str(out) and grant.get('model') == 'gpt-6-astra'
                    and grant.get('limit') == 40 and grant.get('permit_real_provider') is True)
        if not approved:
            parser.error('Authorization does not match the requested episode')
        try:
            cost = authorized_cost(grant, 'authorized_microdollars')
        except (KeyError, ValueError):
            parser.error('Authorization must state the provider cost ceilings or explicitly leave both unset')
        auth_path = args.codex_home / 'auth.json'
        if not auth_path.is_file():
            parser.error('The selected isolated CLI home has no configured authentication')
        mode = json.loads(auth_path.read_text()).get('auth_mode')
        endpoints = {'chatgpt': 'https://chatgpt.com/backend-api/codex',
                     'apikey': 'https://api.openai.com/v1'}
        if mode not in endpoints:
            parser.error('Unsupported CLI authentication mode')
        upstream = endpoints[mode]
    if args.arm in {'P', 'TP'} and (not args.prefix_proof or
            args.codex.resolve() != Path(__file__).with_name('isolated_cli.py').resolve()):
        parser.error('P requires a prefix attestation and the fixed virtual-path CLI')
    vision_factory = None
    if args.vision_proof or args.sam_checkpoint:
        if not args.authorized_run or not args.vision_proof or not args.sam_checkpoint:
            parser.error('Real visual inference requires model authorization, checkpoint and L3 proof')
        if grant.get('permit_vision_prefetch') is not True or grant.get('isolated_vision_resources') is not True:
            parser.error('Vision prefetch and independent compute must be included in the batch authorization')
        from .sam_worker import real_vision_factory
        vision_factory = real_vision_factory(args.sam_checkpoint.resolve(), args.vision_proof.resolve(),
                                             isolated_budget=True)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'slot.json').write_text(json.dumps(row, indent=2) + '\n')
    os.environ.update(environment)
    def transform(folder):
        config = {}
        if args.arm in {'T', 'TP'}:
            config['tools'] = ('mcp__pyrualean', {'python', 'finish'})
        if args.arm in {'P', 'TP'}:
            proof = json.loads(args.prefix_proof.read_text())
            guide = (folder / 'prompt.txt').read_text().split('# Task card', 1)[0]
            config.update(guide=guide, stable_developer_prefix=True,
                          expected_developer=proof['developer_contents'])
        return config

    adapter = PlayAdapter(
        upstream=upstream, home=args.codex_home, out=out / 'episode',
        mock=args.execute_local_fixture, transform=transform, cost=cost, vision_factory=vision_factory,
    )
    return adapter.run(episode_args(row, out / 'episode', args.codex_home,
                                    args.codex, args.vla, args.sam))


if __name__ == '__main__':
    sys.exit(main())
