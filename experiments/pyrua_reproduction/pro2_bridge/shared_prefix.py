"""Qualify the fixed Long 8 prefix over the real worker and gate each later boot."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .dynamic_1024 import AuditedRemote

CASES = ('BASE', 'D07', 'D10')
SPEC = dict(suite='libero_10', task_id=8, seed=143, init_state_id=1, max_steps=520,
            control_mode='relative', camera_width=1024, camera_height=1024)
TRIGGER = 29


def summarize(reply):
    obs = reply['observation']
    audit = reply['sensor_audit']
    return {
        'state': audit['shared_prefix_state'],
        'trigger_step': audit['trigger_step'],
        'goals': reply.get('goal_predicate_progress', reply.get('info', {}).get('goal_predicate_progress')),
        'nonrgb': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in obs.items()
                   if not k.endswith('_image')},
    }, {k: v for k, v in obs.items() if k.endswith('_image')}


def compare_images(a, b):
    assert a.keys() == b.keys()
    diffs = {}
    for name in a:
        if np.array_equal(a[name], b[name]):
            continue
        assert a[name].shape == b[name].shape
        delta = np.abs(a[name].astype(np.int16) - b[name].astype(np.int16))
        changed = int(np.any(delta, axis=-1).sum())
        peak = int(delta.max())
        # Accept the previously isolated display-equivalent raster jitter,
        # while rejecting any scene, camera, or frame-content divergence.
        assert changed <= 16 and peak <= 1, (name, changed, peak)
        diffs[name] = [changed, peak]
    return diffs


class PrefixGuard:
    def __init__(self, qualification, case):
        self.proof = json.loads(qualification.read_text())
        assert self.proof['passed']
        self.case = case
        self.pictures = np.load(qualification.with_name('prefix-images.npz'))
        self.checks = []

    def check(self, reply):
        step = reply.get('next_step_index', 0)
        if step > len(self.proof['actions']):
            return
        point, pictures = summarize(reply)
        expected = self.proof['cases'][self.case][step]
        assert expected == point, (self.case, step, 'simulation state or sensor packet differs')
        trigger = self.proof['official_trigger_step']
        tag = 'BASE' if step <= trigger else self.case
        self.checks.append(compare_images(
            {k: self.pictures[f'{tag}:{step}:{k}'] for k in pictures}, pictures,
        ))
        if step == len(self.proof['actions']):
            self.pictures.close()

    def close(self):
        self.pictures.close()


def check_rng(run):
    seen = {}
    summaries = {}
    for case in CASES:
        log = run / 's143' / case / 'native-vla-rng.jsonl'
        if not log.is_file():
            continue
        count = 0
        for line in log.open():
            entry = json.loads(line)
            if entry['event'] != 'before_predict':
                continue
            count += 1
            assert entry['matched_ordinal'] == count
            state = (entry['seed'], entry['cpu_rng_sha256'], entry['cuda_rng_sha256'])
            assert seen.setdefault(count, state) == state, (case, count, 'unmatched VLA RNG')
        assert count > 0
        summaries[case] = count
    (run / 'vla-rng-match.json').write_text(json.dumps(summaries, indent=2) + '\n')


def qualify(url, source, output):
    archived = json.loads(source.read_text())
    actions = [r['requested'] for r in archived['official']['BASE']['actions'][:TRIGGER + 1]]
    assert len(actions) == TRIGGER + 1
    runs, golden, differences = {}, {}, {}
    initial = None
    for case in CASES:
        remote = AuditedRemote(url)
        runs[case], differences[case] = [], {}
        try:
            previous_pictures = None
            remote.reset(**SPEC, variant=case)
            fingerprint = remote.reply['environment_reproducibility']['initial_state_fingerprint']
            if initial is None:
                initial = fingerprint
            assert fingerprint == initial
            for step in range(len(actions) + 1):
                if step:
                    remote.step(np.asarray(actions[step-1], dtype=np.float32))
                point, pictures = summarize(remote.reply)
                runs[case].append(point)
                if step <= TRIGGER:
                    assert point['trigger_step'] is None
                    if case != 'BASE':
                        assert point == runs['BASE'][step], (case, step, 'pre-trigger state differs')
                        differences[case][step] = compare_images(
                            {k: golden[f'BASE:{step}:{k}'] for k in pictures}, pictures,
                        )
                if step == TRIGGER:
                    previous_pictures = pictures
                if case == 'BASE' or step > TRIGGER:
                    golden.update({f'{case}:{step}:{k}': v.copy() for k, v in pictures.items()})
            end = runs[case][-1]
            assert end['state'] == runs['BASE'][-1]['state'], 'shared trigger action changed physical state'
            assert end['goals'] == runs['BASE'][-1]['goals']
            assert end['trigger_step'] == (None if case == 'BASE' else TRIGGER)
            if case != 'BASE':
                for name, img in pictures.items():
                    if case == 'D10':
                        assert np.array_equal(img, previous_pictures[name])
                    else:
                        assert not np.array_equal(img, golden[f'BASE:{TRIGGER + 1}:{name}'])
        finally:
            remote.close_transport()
    np.savez(output.with_name('prefix-images.npz'), **golden)
    report = dict(passed=True, initial_state_fingerprint=initial, actions=actions,
                  cases=runs, pretrigger_rgb_differences=differences, official_trigger_step=TRIGGER)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('Shared prefix passed: frames 0–29; same trigger action at 30; D07/D10 fired at 29', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('url')
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    qualify(args.url, args.source, args.output)
