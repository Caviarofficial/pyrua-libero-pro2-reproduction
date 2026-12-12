"""Export masked review assets only after the frozen development batch ends.

Version and official verdict are kept out of the public review package. This
is procedural masking, not access control or a guarantee of reviewer blinding.
Previously inspected cases must be disclosed when labels are collected.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

root = Path(os.environ['PYRUA_STUDY_ROOT'])
report = json.loads((root / 'development-analysis.json').read_text())
if report['completed_rows'] != report['planned_rows'] or report['completed_pairs'] != 24:
    raise SystemExit('Complete and audit all 48 development rows before case selection')
target = root / 'masked-review'
if target.exists():
    raise SystemExit('Review package already exists; do not replace a frozen selection')


def digest(key):
    return hashlib.sha256(('masked-review-v1/' + key).encode()).hexdigest()


def retain(source, destination):
    if not source.is_file():
        raise ValueError(f'Missing review evidence: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return hashlib.sha256(destination.read_bytes()).hexdigest()


failures = [p for p in report['pairs'] if p['outcome'] != 'A+B+']
key = lambda p: f"{p['suite']}/{p['task']}/{p['seed']}"
controls = sorted([p for p in report['pairs'] if p['outcome'] == 'A+B+'],
                  key=lambda p: digest(key(p)))[:len(failures)]
selection = sorted(failures + controls, key=lambda p: digest('pair/' + key(p)))
private = {'pair_selection': [], 'observation_mapping': [], 'previously_exposed': [
    '02-B-libero_object_swap-t0-s1', '04-B-libero_object_swap-t0-s2',
    '09-B-libero_object_swap-t2-s1'],
    'warning': 'Source mapping and outcomes must not be read during masked labeling. Prior exposure prevents a full-blinding claim.'}
public_pairs = []
for pair in selection:
    identifier = digest('pair/' + key(pair))[:12]
    order = ['A', 'B'] if int(digest('arm/' + key(pair)), 16) % 2 == 0 else ['B', 'A']
    files = {}
    mapping = {}
    for mask, arm in zip(['X', 'Y'], order):
        relative = Path('pairs') / identifier / f'{mask}.mp4'
        source = Path(pair['arms'][arm]['episode']) / 'episode.mp4'
        files[mask] = {'file': str(relative), 'sha256': retain(source, target / relative)}
        mapping[mask] = {'arm': arm, 'episode': str(source.parent)}
    public_pairs.append({'case_id': identifier, 'videos': files,
                         'first_supported_divergence': None, 'reviewer_prior_exposure': None})
    private['pair_selection'].append({'case_id': identifier, 'outcome': pair['outcome'],
                                      'source': key(pair), 'mapping': mapping})
observations = []
unmapped = []
for candidate in sorted(report['candidate_cells'], key=lambda c: digest(c['episode'] + '/' + str(c['cell']))):
    episode = Path(candidate['episode'])
    identifier = digest('observation/' + episode.name + '/' + str(candidate['cell']))[:12]
    ledger = [json.loads(line) for line in (episode / 'calls.jsonl').read_text().splitlines()]
    if any(c.get('stateful') and not c.get('env_steps') for c in ledger):
        unmapped.append(identifier)
        private['observation_mapping'].append({'case_id': identifier, 'episode': str(episode),
                                               'status': 'manual_zero_step_alignment_required'})
        continue
    moving = [c for c in ledger if c.get('stateful') and c.get('env_steps', 0) > 0]
    last = candidate['moving_call_indices'][-1]
    position = next(i + 1 for i, call in enumerate(moving) if call['index'] == last)
    states = json.loads((episode / 'states.json').read_text())['steps']
    if len(states) != len(moving) + 1:
        raise ValueError('Snapshot/action mapping requires manual audit')
    files = {}
    # Both images precede the next cell; no future-state evidence is exposed.
    for timing, snapshot in [('before_pick', states[position - 1]), ('at_boundary', states[position])]:
        for camera in ['wrist_high.png', 'agentview_high.png']:
            relative = Path('observations') / identifier / f'{timing}-{camera}'
            source = episode / camera / f"{snapshot['step_idx']:02d}.png"
            files[f'{timing}/{camera}'] = {'file': str(relative), 'sha256': retain(source, target / relative)}
    result = json.loads((episode / 'result.json').read_text())
    observations.append({'case_id': identifier, 'task_language': result['task_language'],
                         'images': files, 'held_target_evidence': None,
                         'visual_readability': None, 'reviewer_prior_exposure': None})
    private['observation_mapping'].append({'case_id': identifier, 'episode': str(episode),
                                           'cell': candidate['cell'], 'snapshot': position,
                                           'official_success': result['environment_success']})
target.mkdir(parents=True, exist_ok=True)
public = {'scope': 'Development-only diagnostic review', 'pairs': public_pairs,
          'observation_cases': observations, 'manual_alignment_pending_case_ids': unmapped,
          'rubric': {
              'first_supported_divergence': ['observation', 'perception', 'grasp', 'carry', 'placement', 'decision', 'budget', 'unknown'],
              'held_target_evidence': ['visible_held_target', 'visible_empty_gripper', 'visible_wrong_object', 'unknown'],
              'visual_readability': ['interpretable', 'uncertain'],
              'prior_exposure': 'Disclose previously viewed case, source, or verdict; masking does not erase prior knowledge.'}}
(target / 'review.json').write_text(json.dumps(public, ensure_ascii=False, indent=2) + '\n')
(root / 'masked-review-private-mapping.json').write_text(json.dumps(private, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'pair_cases': len(public_pairs), 'observation_cases': len(observations),
                  'manual_alignment_pending': len(unmapped), 'verdicts_excluded_from_public': True}))
