"""Check mechanism-specific evidence and report coverage for each selected case."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

EXPECTED = {
    'S01': 'static_pose_transform', 'S05': 'static_asset_placed',
    'S11': 'static_asset_placed', 'S12': 'static_asset_placed',
    'S15': 'camera_extrinsics_changed', 'S17': 'robot_initial_state_changed',
    'S20': 'fixed_action_delay', 'S21': 'semantic_paraphrase',
    'D01': 'dynamic_state_change', 'D02': 'dynamic_state_change',
    'D04': 'dynamic_asset_entered', 'D05': 'dynamic_asset_entered',
    'D14': 'command_drop_repeat', 'D18': 'dynamic_state_change',
    'D21': 'runtime_language_clarification',
}


def read(path):
    return json.loads(path.read_text())


def compare(case, d, host):
    rows = d['rgbd']
    trigger = rows[-1]['trigger_step']
    events = rows[-1]['events']
    sample = trigger + 1 if trigger is not None else (9 if case == 'S20' else 0)
    left = next((r for r in host.get('case', []) if r['step'] == sample), None)
    right = next((r for r in host.get('base', []) if r['step'] == sample), None)
    action_differences = [a['step'] for a in d['official_actions']
                          if a['requested'] != a['effective']]
    check = {
        'event_observed': any(e['event']==EXPECTED[case] for e in events),
        'trigger_observed': not case.startswith('D') or trigger is not None,
        'same_reset': d.get('same_reset',False),
        'same_effective_actions': d.get('same_effective_actions',False),
        'host_projection_verified': host.get('passed',False),
        'case_and_base_snapshot': left is not None and right is not None,
    }
    if left and right:
        if case in {'S21','D21'}:
            check['public_language_changed'] = left['language'] != right['language']
            if case == 'D21':
                old = next(r for r in host['case'] if r['step']==trigger)
                check['public_language_updated_at_trigger'] = old['language'] != left['language']
        elif case == 'S17':
            check['visible_robot_state_changed'] = left['eef'] != right['eef']
        else:
            check['visible_scene_changed'] = any(
                all(left['cameras'][camera][kind] != right['cameras'][camera][kind]
                    for kind in ('rgb','depth','world'))
                for camera in left['cameras'])
    if case == 'D04':
        check['occluder_restored'] = any(e['event']=='dynamic_asset_restored' for e in events)
    if case == 'D14':
        prev = d['official_actions'][trigger-1]['effective'] if trigger else None
        check['commands_repeated'] = bool(prev and action_differences and
            all(d['official_actions'][i]['effective'] == prev for i in action_differences))
    if case == 'S20':
        first = next(r for r in host['case'] if r['step']==2)
        late = next(r for r in host['case'] if r['step']==9)
        check['action_delayed'] = bool(action_differences)
        check['delay_holds_all_modalities'] = rows[2]['hashes'] == rows[9]['hashes'] and (
            first['cameras']==late['cameras'] and first['eef']==late['eef'])
    mismatches = []
    for a,b in zip(d['official'], rows):
        differs = [k for k,v in a['hashes'].items() if b['hashes'].get(k) != v]
        differs += [k for k in ('events','trigger_step','decision','language') if a[k]!=b[k]]
        if differs:
            mismatches.append({'frame':a['index'],'fields':differs})
    pass_mechanism = all(check.values())
    return {
        'task':[d['suite'],d['task']], 'steps':len(rows)-1, 'trigger':trigger,
        'checks':check, 'event_names':[e['event'] for e in events],
        'effective_action_changes':action_differences,
        'strict_rgb_equivalence':d.get('aligned',False),
        'mismatches':mismatches,'rgb_differences':d.get('rgb_differences',[]),
        'mechanism_passed':pass_mechanism,
        'status': 'pass' if pass_mechanism and d.get('aligned') else
                  'mechanism_passed_rgb_repeatability_pending' if pass_mechanism else 'needs_work',
    }


if __name__ == '__main__':
    root = Path(sys.argv[1])
    formal = Path(sys.argv[2])
    frozen = read(formal / 'acceptance-report.json')['source_hashes']
    changed = [path for path,digest in frozen.items()
               if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest]
    plan = read(root.parent / 'proposed-cases.json')['waves'][0]
    allowed = {(r['suite'],r['base_task_id'],r['case_id']) for r in plan}
    results = {}
    for case in EXPECTED:
        path = root / {'D01':'d01-recheck','D05':'d05-planned-native'}.get(case,'native')
        if case == 'D05' and (root/'d05-planned-repeat/D05-host.json').exists():
            path = root/'d05-planned-repeat'
        data = read(path / f'{case}.json')
        assert (data['suite'],data['task'],case) in allowed and data['resolution']==1024
        host = read(path / f'{case}-host.json')
        results[case] = compare(case,data,host)
        if case == 'D01':
            results[case]['first_attempt_strict_rgb_equivalence'] = read(root/'native/D01.json')['aligned']
        if case == 'D05':
            results[case]['first_task_trigger'] = read(root/'native/D05.json')['rgbd'][-1]['trigger_step']
    summary = {'count':len(results),'status_counts':dict(Counter(r['status'] for r in results.values())),
               'cases':results,'frozen_files_checked':len(frozen),'frozen_files_changed':changed}
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    for case,r in results.items():
        print(case,r['status'],r['trigger'],r['mismatches'],
              [k for k,v in r['checks'].items() if not v])
    assert not changed
