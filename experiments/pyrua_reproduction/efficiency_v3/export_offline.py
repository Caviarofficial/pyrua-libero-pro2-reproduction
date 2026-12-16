"""Build the portable, offline-only v3 source and evidence package."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

from .replay import episode_events, read, replay_events
from .runner import STUDY
from .verify import finish_pair_events, verify_finish_pair

ROOT = Path(__file__).resolve().parents[3]
PKG = 'experiments/pyrua_reproduction/efficiency_v3'
REPORT = STUDY.relative_to(ROOT).as_posix()

SUMMARY_FILES = (
    'slots.csv', 'pilot.csv', 'confirm.csv', 'exit-plan.json', 'ablation-plan.json',
    'vision-plan.json', 'confirm-plan.json', 'terminal.csv', 'wire-combined.csv',
    'vision.csv', 'vision-archive-windows.csv', 'historical-repeat-variation.json',
    'freeze.diff', 'faults.json', 'coverage.json', 'local-http-check.json',
    'sam3-same-frame-real-02.json', 'sam3-same-frame-report.md', 'sam3-window-crosscheck.json',
    'vision-decision.json', 'prefix-wire-summary.json', 'wire-audit-smoke.json', 'exit-batch-journal-replay.json',
    'exit-batch-report-check.json', 'confirm-report-check.json', 'delivery-table-check.json',
    'robocasa-terminals.json', 'robosuite-body-terminals.json', 'offline.md',
    'completion-audit.md', 'rollback.md', 'launchbook.md', 'portability.md', 'sampling.md',
    'pro2-full-play-02/play/episode/v3-close.json',
    'pro2-parallel-terminal-01/play/episode/v3-close.json',
    'pro2-vision-fallback-01/play/vision-fallback.json',
    'pro2-finish-pair-01/play/finish-pair.json',
)


PORTABLE_README = """# PyRUA v3 离线复核包

本包包含候选源码、测试、排程、已保留的无模型证据和可独立复核的精简终局事件。
正式原版运行环境、本地模型权重、凭据、录像和真实请求正文均由外部环境提供。

在解包根目录运行以下命令。纯离线复核使用 Python 3.11 或更高版本。
没有 bubblewrap 时，虚拟挂载的子测试会跳过并计入报告。

    V3=experiments.pyrua_reproduction.efficiency_v3
    REPORTS=reports/pyrua-pro2-plan/efficiency-v3
    python3 -m "$V3.verify" --stage fault-injection --offline
    python3 -m "$V3.verify" --stage local-http --no-model
    python3 -m "$V3.replay" --module terminal --all --offline --compact "$REPORTS/terminal-history.jsonl.gz"
    python3 -m "$V3.supervisor" --plan "$REPORTS/exit-plan.json" --root /tmp/pyrua-v3-preview

精简日志来自正式历史归档，仅保留终局、请求使用量和必要标识。它能重算 132 回合
终局清单和折算费用。原始 RGB-D、全部提示、工具回执归因、完整历史评测与模型实测
需要原始归档和依赖环境。HTTP 检查复核包内保存的结果，实际重跑需重新准备官方服务。

[离线证据](reports/pyrua-pro2-plan/efficiency-v3/offline.md) ·
[部署状态](reports/pyrua-pro2-plan/efficiency-v3/release.json) ·
[实测启动说明](reports/pyrua-pro2-plan/efficiency-v3/launchbook.md)
"""


def compact_history():
    sink = io.BytesIO()
    totals = {'episodes': 0, 'requests': 0, 'retained': 0, 'suppressed': 0}
    index = STUDY.parent / 'improvement/132动作证据时间线.jsonl'
    with gzip.GzipFile(fileobj=sink, mode='wb', mtime=0) as compressed:
        for item in list(read(index))[1:]:
            observations, requests = episode_events(item)
            observation_keys = ('event', 'time_unix', 'step', 'request_id', 'episode_id',
                                'session_id', 'last_request_id', 'step_count', 'terminated',
                                'truncated', 'success')
            observations = [
                {key: row[key] for key in observation_keys if key in row}
                for row in observations
            ]
            compact_requests = []
            for row in requests:
                if row['event'] not in {'request_admitted', 'stream_closed', 'response_completed'}:
                    continue
                entry = {key: row[key] for key in ('event', 'index', 'time_unix', 'response_id')
                         if key in row}
                if row['event'] == 'response_completed':
                    usage = row['usage']
                    entry['usage'] = {
                        'input_tokens': usage['input_tokens'], 'output_tokens': usage['output_tokens'],
                        'input_tokens_details': {'cached_tokens': usage['input_tokens_details']['cached_tokens']},
                    }
                compact_requests.append(entry)
            brief = {key: item[key] for key in ('episode_id', 'success')}
            result = replay_events(brief, observations, compact_requests)
            totals['episodes'] += 1
            for key in ('retained', 'suppressed'):
                totals[key] += result[key]
            totals['requests'] += result['retained'] + result['suppressed']
            record = {'entry': brief, 'observations': observations, 'requests': compact_requests}
            compressed.write((json.dumps(record, separators=(',', ':')) + '\n').encode())
    if totals != {'episodes': 132, 'requests': 1218, 'retained': 958, 'suppressed': 260}:
        raise ValueError(f'Incomplete compact replay: {totals}')
    return sink.getvalue(), totals


def export(output):
    test_sources = list((ROOT / PKG).glob('*.py')) + list((ROOT / PKG).glob('*.sh'))
    source_files = test_sources + [STUDY / name for name in SUMMARY_FILES]
    for kind in ('success', 'truncated', 'running'):
        folder = STUDY / 'pro2-cli-chain-04/chain' / kind
        source_files.append(folder / 'result.json')
        if kind != 'running':
            source_files.append(folder / 'official.json')
    source_files.extend([
        ROOT / '改进方案v3.md',
        ROOT / 'PyRUA原版132效率复盘与方案.md',
        STUDY.parent / 'efficiency132/requests.csv',
        STUDY.parent / 'efficiency132/summarize.py',
    ])
    files = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in source_files}
    compact, totals = compact_history()
    files[f'{REPORT}/terminal-history.jsonl.gz'] = compact
    finish_events = finish_pair_events(STUDY)
    finish_result = verify_finish_pair(finish_events)
    files[f'{REPORT}/finish-pair-events.json'] = (json.dumps(finish_events, indent=2) + '\n').encode()
    inventory = json.loads((STUDY / 'inventory-current.json').read_text())
    files[f'{REPORT}/inventory-current.json'] = (
        json.dumps({key: inventory[key] for key in ('sources', 'slots')}, indent=2) + '\n'
    ).encode()
    files['README.md'] = PORTABLE_README.encode()
    release = {
        'stage': 'offline_evaluation_bundle', 'deployment': 'disabled',
        'weights_included': False, 'credentials_included': False,
        'official_runtime_included': False, 'has_real_provider_usage_from_v3': False,
        'counts': totals,
        'finish_pair': finish_result,
        'status': {'R': 'offline_validated', 'T': 'local_request_validated',
                   'P': 'local_request_validated', 'V': 'cpu_parity_passed_controlled_window_missed_disabled',
                   'K': 'not_selected'},
        'sha256': {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    }
    files[f'{REPORT}/release.json'] = (json.dumps(release, indent=2) + '\n').encode()
    with zipfile.ZipFile(output, mode='x') as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith('/isolated_cli.py') else 0o100644) << 16
            archive.writestr(info, data)
    return {'files': len(files), 'bytes': output.stat().st_size, **totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != '.zip':
        parser.error('The portable package uses the .zip extension')
    print(json.dumps(export(args.out)))


if __name__ == '__main__':
    main()
