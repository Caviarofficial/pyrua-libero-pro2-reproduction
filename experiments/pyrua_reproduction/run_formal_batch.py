"""Serial small-cohort dispatcher; a passed acceptance report is mandatory."""
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['PYRUA_FORMAL_ROOT'])

def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')

def verify_gate():
    gate = json.loads((ROOT / 'acceptance-report.json').read_text())
    if gate.get('passed') is not True or not all(c['passed'] for c in gate['checks']):
        raise RuntimeError('Configuration acceptance has not passed')
    for name, digest in gate['source_hashes'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Configuration changed after acceptance: {name}')

def main():
    verify_gate()
    target = ROOT / 'development'
    target.mkdir(exist_ok=True)
    allocation = json.loads((HERE / 'allocation.json').read_text())
    rows = [r for r in allocation['rows'] if r['split'] == 'development']
    assert len(rows) == 48
    records = []
    for index, row in enumerate(rows):
        verify_gate()
        name = f'{index:02d}-{row["arm"]}-{row["suite"]}-t{row["task"]}-s{row["seed"]}'
        output = target / name
        record_path = target / (name + '.attempt.json')
        if output.exists() or record_path.exists():
            raise RuntimeError(f'Existing attempt must be reviewed explicitly: {name}')
        command = [os.environ['PYRUA_PYTHON'], str(HERE / 'formal_runtime.py'), row['arm'], '--suite', row['suite'], '--task', str(row['task']), '--seed', str(row['seed']), '--out', str(output)]
        record = {'index': index, **row, 'output': str(output), 'started_unix': time.time(), 'returncode': None}
        write(record_path, record)
        write(ROOT / 'batch-status.json', {'status': 'running', 'current': record, 'completed': len(records), 'total': len(rows), 'pid': os.getpid()})
        with (target / (name + '.dispatcher.log')).open('wb') as log:
            run = subprocess.run(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        home_path = output / 'codex-home-location.txt'
        if home_path.exists():
            sessions = Path(home_path.read_text().strip()) / 'sessions'
            if sessions.exists(): shutil.copytree(sessions, output / 'rollout-evidence')
        record['returncode'] = run.returncode
        infrastructure_errors = []
        if run.returncode == 0:
            transport = json.loads((output / 'transport-report.json').read_text())
            if transport['returncode'] != 0 and transport['stop_reason'] != 'call_budget':
                infrastructure_errors.append('Unexpected runtime exit without budget exhaustion')
            for rollout in (output / 'rollout-evidence').rglob('*.jsonl'):
                for line in rollout.open():
                    event = json.loads(line)
                    payload = event.get('payload', {})
                    if event.get('type') != 'response_item' or payload.get('type') != 'function_call_output': continue
                    blocks = payload.get('output', [])
                    for block in blocks if isinstance(blocks, list) else []:
                        content = block.get('text', '')
                        if any(marker in content for marker in ['segmentation service call failed', 'CUDA out of memory', 'mat1 and mat2 must have the same dtype']):
                            infrastructure_errors.append(content[:1000])
            if infrastructure_errors: record['returncode'] = 1
        record['component_errors'] = infrastructure_errors
        record['finished_unix'] = time.time()
        write(record_path, record)
        if record['returncode']:
            write(ROOT / 'batch-status.json', {'status': 'stopped_for_technical_review', 'current': record, 'completed': len(records), 'total': len(rows)})
            raise SystemExit(f'Technical review needed: {name}')
        state = json.loads((output / 'episode/states.json').read_text())
        record['official_success'] = bool(state['steps'][-1]['terminated'])
        record['transport'] = json.loads((output / 'transport-report.json').read_text())
        records.append(record)
        write(record_path, record)
        write(ROOT / 'batch-progress.json', records)
        if index % 2 == 1:
            previous = Path(records[-2]['output'])
            cameras = {}
            for camera in ['agentview_high.png', 'wrist_high.png']:
                paths = [sorted((r / 'episode' / camera).glob('*.png'))[0] for r in [previous, output]]
                with Image.open(paths[0]) as left, Image.open(paths[1]) as right:
                    cameras[camera] = left.size == right.size and ImageChops.difference(left.convert('RGB'), right.convert('RGB')).getbbox() is None
            write(target / (name + '.initial-comparison.json'), cameras)
            if not all(cameras.values()):
                write(ROOT / 'batch-status.json', {'status': 'stopped_for_initial_state_review', 'current': record, 'completed': len(records), 'total': len(rows)})
                raise SystemExit('Initial state mismatch; retain both attempts for review')
    subprocess.run([os.environ['PYRUA_PYTHON'], str(HERE / 'summarize_formal.py')], cwd=HERE, check=True)
    write(ROOT / 'batch-status.json', {'status': 'complete', 'completed': len(records), 'total': len(rows), 'finished_unix': time.time()})

if __name__ == '__main__': main()
