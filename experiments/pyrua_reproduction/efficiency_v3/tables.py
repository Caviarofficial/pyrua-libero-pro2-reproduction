"""Export review tables from an existing v3 batch without launching work."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .accounting import reconcile
from .batch import attempt_ledger
from .report import summarize_batch
from .review import CONTROLS, capture_attempt, first_difference
from .score import classify_attempt, request_metrics


KEYS = ('job', 'arm', 'slot', 'attempt', 'status')
FIELDS = {
    'attempts': KEYS + ('requests', 'microdollars', 'unknown', 'above_request_ceiling'),
    'requests': KEYS + ('event', 'index', 'local_sequence', 'phase', 'first', 'input_tokens',
                        'cached_tokens', 'output_tokens', 'microdollars', 'model_requested', 'model_returned',
                        'tools_input_tokens', 'tools_cached_tokens', 'tools_sha256',
                        'developer_prefix_digests', 'guide_positions', 'wire_sha256'),
    'terminal': KEYS + ('success', 'terminal_kind', 'official_steps', 'requests', 'microdollars',
                        'local_followup_denied', 'phases'),
    'vision': KEYS + ('event', 'time_unix', 'sequence', 'wall_ns', 'calling_thread_cpu_ns',
                      'cancelled_before_running', 'reason', 'exception_type'),
    'pairs': ('slot', 'control', 'candidate', 'control_success', 'candidate_success',
              'control_microdollars', 'candidate_microdollars', 'control_requests', 'candidate_requests'),
}


def put_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, FIELDS[path.stem])
        writer.writeheader()
        for row in rows:
            entry = {key: row.get(key) for key in FIELDS[path.stem]}
            writer.writerow({key: json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                             if isinstance(value, (list, dict)) else value for key, value in entry.items()})


def review_pairs(scored, stage):
    control, variants = CONTROLS[stage]
    pairs = []
    flips = ['# 配对翻转', '']
    for slot, arms in sorted(scored.items()):
        if control not in arms:
            continue
        left, left_path = arms[control]
        for candidate in variants:
            if candidate not in arms:
                continue
            right, right_path = arms[candidate]
            metrics = ('success', 'microdollars', 'requests')
            pairs.append({'slot': slot, 'control': control, 'candidate': candidate,
                          **{f'control_{key}': left[key] for key in metrics},
                          **{f'candidate_{key}': right[key] for key in metrics}})
            if right['success'] == left['success']:
                continue
            before, after = capture_attempt(left_path), capture_attempt(right_path)
            differences = first_difference(before, after)
            flips.extend([
                f'## {slot} · {control}/{candidate}', '',
                f'成功翻转 {int(left["success"])} → {int(right["success"])}。'
                f'官方终局步号 {before["official_steps"]} 与 {after["official_steps"]}。', '',
                *('    ' + line for line in json.dumps(differences, ensure_ascii=False, indent=2).splitlines()), '',
            ])
            for arm, item in ((control, before), (candidate, after)):
                video = item['artifacts'].get('episode.mp4')
                if video:
                    flips.append(f'- [{arm} 录像](<{video}>)')
            flips.extend(['', '首个差异是复盘索引。因果归因和录像时点需要人工核对。', ''])
    if len(flips) == 2:
        flips.append('当前已齐配对中没有成败翻转。')
    return pairs, '\n'.join(flips) + '\n'


def export_tables(batch, destination):
    """Build all artifacts from the same accepted-attempt and request evidence."""
    summary = summarize_batch(batch)
    envelope = json.loads((batch / 'manifest.lock.json').read_text())
    jobs = {job['id']: job for job in envelope['manifest']['jobs']}
    requests, terminals, vision = [], [], []
    scored = defaultdict(dict)
    for status in summary['attempts']:
        attempt = batch / status['job'] / status['attempt']
        labels = {key: status[key] for key in KEYS}
        wire = attempt_ledger(attempt)
        _, usage = reconcile(wire)
        if status['status'] == 'accepted':
            result = classify_attempt(attempt / 'run', jobs[status['job']]['slot'])
            scored[status['slot']][status['arm']] = result, attempt
            terminals.append({**labels, **result})
            metrics = result['model_receipts']
        else:
            metrics = request_metrics(wire)
        for row in metrics:
            charge = usage.get(row['index'])
            requests.append({**labels, **row, 'event': 'upstream_request',
                             'microdollars': charge.microdollars if charge is not None else None})
        for row in wire:
            event = row['event']
            if event == 'post_terminal_request':
                requests.append({**labels, 'event': 'local_terminal_denial', 'local_sequence': row['count'],
                                 'microdollars': 0})
            if event.startswith('prefetch_'):
                vision.append({**labels, **row})
    pairs, flips = review_pairs(scored, summary['stage'])
    tables = {'attempts': summary['attempts'], 'requests': requests, 'terminal': terminals,
              'vision': vision, 'pairs': pairs}
    notes = ['# 批次汇总', '', f'阶段 {summary["stage"]}，计划 {summary["planned_episodes"]} 回合。',
             f'归档终局 {len(terminals)} 条，完整配对对照 {len(pairs)} 条，'
             f'技术或中断尝试 {summary["failed_or_interrupted_attempts"]} 条。', '',
             '费用来自请求用量和研究费率。账单未知留空。'
             '逐对翻转和首个不同事件见 [flips.md](flips.md)。', '',
             '完整统计、试跑筛查与区间见 [summary.json](summary.json)。', '']
    if 'runtime' not in envelope:
        notes.extend(['当前归档缺少运行身份锁，报告用于离线验收。', ''])
    elif not summary.get('all_pairs_completed', True):
        notes.extend(['正式配对未齐。当前结果只覆盖已经归档的回合。', ''])
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix='.v3-tables-', dir=destination.parent) as scratch:
        staged = Path(scratch) / 'tables'
        staged.mkdir()
        for name, rows in tables.items():
            put_csv(staged / f'{name}.csv', rows)
        (staged / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        (staged / 'flips.md').write_text(flips)
        (staged / 'summary.md').write_text('\n'.join(notes))
        runtime = envelope.get('runtime')
        if runtime:
            frozen = runtime['inputs']['frozen_acceptance']['sha256']
            lines = [f'Frozen source inventory SHA-256 {frozen}', '',
                     'Local execution source inventory with SHA-256']
            lines.extend(f'{digest}  {path}' for path, digest in sorted(runtime['sources'].items()))
            (staged / 'sources.diff').write_text('\n'.join(lines) + '\n')
            (staged / 'manifest.lock.json').write_text(json.dumps(envelope, ensure_ascii=False, indent=2) + '\n')
            (staged / 'environment.json').write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + '\n')
        staged.rename(destination)
    return {name: len(rows) for name, rows in tables.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_tables(args.batch.resolve(), args.out.resolve())))


if __name__ == '__main__':
    main()
