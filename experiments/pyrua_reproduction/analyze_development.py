"""Describe completed allocation pairs; never substitute process exit for success."""
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['PYRUA_STUDY_ROOT'])
subprocess.run([sys.executable, str(HERE / 'summarize_development.py')], check=True)
rows = json.loads((ROOT / 'development-summary.json').read_text())
subprocess.run([sys.executable, str(HERE / 'audit_usage.py')], check=True)
usage = {r['episode']: r for r in json.loads((ROOT / 'development-usage-audit.json').read_text())}
for row in rows:
    audit = usage.get(row['episode'], {})
    row['usage_bearing_responses'] = audit.get('usage_bearing_responses')
    row['uncached_input_tokens'] = (row['input_tokens'] - row['cached_input_tokens']
                                    if row['input_tokens'] is not None and row['cached_input_tokens'] is not None else None)
finished = [r for r in rows if r['status'] == 'finished']
if any(r['official_success'] is None for r in finished):
    raise ValueError('A terminal process lacks an independently recorded environment verdict')
b_dirs = [r['episode'] for r in finished if r['arm'] == 'B']
audits = []
if b_dirs:
    target = ROOT / 'development-cell-audit-current.json'
    subprocess.run([os.environ.get('PYRUA_PYTHON', sys.executable), str(HERE / 'audit_cells.py'), *b_dirs,
                    '--out', str(target)], check=True)
    audits = json.loads(target.read_text())
groups = collections.defaultdict(dict)
for row in finished:
    groups[(row['suite'], row['task'], row['seed'])][row['arm']] = row
pairs = []
outcomes = collections.Counter()
for (suite, task, seed), arms in groups.items():
    if set(arms) != {'A', 'B'}:
        continue
    b_name = Path(arms['B']['episode']).name
    comparison = ROOT / 'development' / (b_name + '.initial-comparison.json')
    # The comparison is named after whichever arm ran second.
    if not comparison.exists():
        comparison = ROOT / 'development' / (Path(arms['A']['episode']).name + '.initial-comparison.json')
    if not comparison.exists() or not all(json.loads(comparison.read_text()).values()):
        raise ValueError(f'Unqualified initial observations: {suite}/{task}/{seed}')
    outcome = ('A+' if arms['A']['official_success'] else 'A-') + ('B+' if arms['B']['official_success'] else 'B-')
    outcomes[outcome] += 1
    pairs.append({'suite': suite, 'task': task, 'seed': seed, 'outcome': outcome,
                  'initial_images_exact': True, 'arms': arms})
cost = {}
for population, selected in [('all_completed_pairs', pairs),
                             ('joint_success_pairs', [p for p in pairs if p['outcome'] == 'A+B+'])]:
    cost[population] = {}
    for arm in ['A', 'B']:
        current = [p['arms'][arm] for p in selected]
        cost[population][arm] = {'episodes': len(current)}
        for key in ['input_tokens', 'cached_input_tokens', 'uncached_input_tokens', 'output_tokens', 'elapsed_s', 'planner_wall_s', 'startup_s', 'usage_bearing_responses']:
            values = [r[key] for r in current if r[key] is not None]
            cost[population][arm][key] = {'sum': sum(values), 'observed': len(values)}
candidates = [{'episode': e['episode'], 'official_success': e['official_success'], **c}
              for e in audits for c in e['cells'] if c['candidate_missing_wrist_boundary']]
first_candidates = {}
for candidate in candidates:
    first_candidates.setdefault(candidate['episode'], candidate)
tasks = sorted({(next(r['suite'] for r in finished if r['episode'] == c['episode']),
                 next(r['task'] for r in finished if r['episode'] == c['episode']))
                for c in candidates})
report = {
    'scope': 'interim development evidence, not heldout validation',
    'planned_rows': len(rows), 'completed_rows': len(finished), 'completed_pairs': len(pairs),
    'completed_with_transport_warning': [r['episode'] for r in finished if r.get('completion_warning')],
    'saved_trace_execution_by_arm': {
        arm: {'episodes': sum(r['arm'] == arm for r in finished),
              'saved_action_count': sum(r.get('saved_action_count', 0) for r in finished if r['arm'] == arm),
              'reported_vla_chunks': sum(r.get('reported_vla_chunks', 0) for r in finished if r['arm'] == arm),
              'pick_heuristic_false_count': sum(r.get('pick_heuristic_false_count', 0) for r in finished if r['arm'] == arm),
              'scope': 'All finished rows, including unpaired rows. Saved primitive results only; not physical-step counts or audited VLA network attempts.'}
        for arm in ['A', 'B']},
    'outcome_counts': dict(outcomes), 'pairs': pairs, 'cost': cost,
    'candidate_cells': candidates, 'candidate_tasks': tasks,
    'first_candidate_per_episode': list(first_candidates.values()),
    'mechanical_opportunity_coverage': {
        'completed_b_episodes': len(audits),
        'episodes_with_pick': sum(bool(a['pick_events']) for a in audits),
        'pick_calls': sum(len(a['pick_events']) for a in audits),
        'all_missing_wrist_boundaries': len(candidates),
        'episodes_with_first_candidate': len(first_candidates),
        'episode_fraction': len(first_candidates) / len(audits) if audits else None,
        'b_tasks_observed': len({(r['suite'], r['task']) for r in finished if r['arm'] == 'B'}),
        'candidate_tasks_observed': len(tasks),
        'scope': 'Mechanical timing opportunities across all completed B episodes, including contact/no-pick tasks; visual interpretability and benefit not established.'},
    'pick_timing_coverage': dict(collections.Counter(
        event['coverage_category'] for audit in audits for event in audit['pick_events'])),
    'image_delivery_audit': {
        'png_artifact_reads': sum(len(a['image_artifact_reads']) for a in audits),
        'failed_png_artifact_reads': sum(not r['ok'] for a in audits for r in a['image_artifact_reads']),
        'cell_name_block_count_mismatches': [
            {'episode': a['episode'], 'cell': c['cell']} for a in audits for c in a['cells']
            if not c['image_name_block_count_matches']],
        'scope': 'Ledger-observed reads and complete rollout tool-input blocks with image decoding; not provider-side perception verification.'},
    'candidate_gate': {
        'required': 'At least two different tasks with timely, absent and visually interpretable observation opportunities',
        'distinct_tasks_with_mechanical_trigger': len(tasks),
        'passed': False,
        'reason': 'Mechanical eligibility alone does not establish visual readability or prevent outcome-aware selection; manual evidence required.'},
    'limitations': [
        'Requested model name is gpt-6-astra; backend identity remains unverified.',
        'A elapsed_s and B total_wall_s differ in startup accounting; descriptive only until aligned.',
        'A native message budget and B cell budget are not identical model-request budgets.',
        'Usage-bearing response counts exclude failed requests with no usage receipt; they are not cell counts.',
        'No invoice-backed monetary cost; cached input included in reported input tokens.',
        'Candidate trigger audit cannot establish benefit; normal-success triggers retained.',
        'Development exposure and sample size preclude heldout or stable-generalization claims.']}
(ROOT / 'development-analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
lines = ['# 开发集阶段性诊断', '',
         f"已完成 {len(finished)}/{len(rows)} 回合，形成 {len(pairs)} 对初始图像一致的 A/B。",
         '', '| 配对结局 | 数量 |', '|---|---:|']
for outcome in ['A+B+', 'A+B-', 'A-B+', 'A-B-']:
    lines.append(f'| {outcome} | {outcomes[outcome]} |')
lines += ['', f'机械触发候选共 {len(candidates)} 个，覆盖 {len(tasks)} 个不同任务。',
          '尚未据此通过补图改动门槛：仍须确认干预及时性与视觉可判读性。', '',
          '全部已完成配对与共同成功配对的成本分别见 development-analysis.json。',
          '未派发、运行中及中断未生成终局的回合不当作任务失败。', '',
          '本报告为随批次更新的开发证据；不作为留出验证或最终收益结论。']
(ROOT / '开发集阶段性诊断.md').write_text('\n'.join(lines) + '\n')
print(json.dumps({k: report[k] for k in ['completed_rows', 'completed_pairs', 'outcome_counts', 'candidate_tasks']}, ensure_ascii=False))
